import os
import sys
import argparse
import time
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group, get_rank, get_world_size
from torch.amp import GradScaler, autocast

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from models.geomamba_3d import GeoMamba3D
from models.flow import PhysicsLoss, SpectralLoss3D, SpectralTKELoss
from models.boundary import HardBCEnforcer3D
from data.dataset import PDEBenchCFDDataset3D
from utils.validation_3d import sliding_window_inference_3d, compute_energy_spectrum_error

def ddp_setup():
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def get_args():
    parser = argparse.ArgumentParser(description="GeoMamba 3D Training with NIPS Optimizations")
    parser.add_argument("--data_path", type=str, required=True, help="Path to HDF5 data")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Output directory")
    
    # Training Config (Optimized for NIPS submission)
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size per GPU")
    parser.add_argument("--accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (increased to match FNO)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    
    # Model Config
    parser.add_argument("--patch_size", type=int, default=4, help="Token patch size")
    parser.add_argument("--embed_dim", type=int, default=96)
    parser.add_argument("--depths", nargs='+', type=int, default=[2, 2, 2, 2])
    parser.add_argument("--no_checkpoint", action="store_true", help="Disable gradient checkpointing")
    parser.add_argument("--hard_constraint", action="store_true", help="Enable Vector Potential Hard Constraint")
    parser.add_argument("--hard_constraint_start_epoch", type=int, default=0, help="Epoch to start hard constraint (Annealing)")
    
    # Data Config
    parser.add_argument("--crop_size", nargs='+', type=int, default=[64, 64, 64], help="Random crop size (D, H, W)")
    parser.add_argument("--stride", type=int, default=1, help="Data downsampling stride")
    
    # Mode
    parser.add_argument("--independent", action="store_true", help="Run in independent mode (non-DDP) for parallel experiments")
    parser.add_argument("--experiment_id", type=str, default="exp", help="Experiment identifier")
    parser.add_argument("--no_amp", action="store_true", help="Disable AMP (use FP32)")
    
    # Physics Loss Weights
    parser.add_argument("--w_cont", type=float, default=1.0, help="Weight for Continuity Equation")
    parser.add_argument("--w_mom", type=float, default=1.0, help="Weight for Momentum Equation")
    parser.add_argument("--w_pres", type=float, default=0.0, help="Weight for Pressure Equation")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--w_rho", type=float, default=1.0, help="Weight for Density MSE (Data Loss)")
    parser.add_argument("--w_data", type=float, default=1.0, help="Global weight for Data Loss (MSE)")
    
    # Curriculum Learning (Accelerated for faster convergence)
    parser.add_argument("--warmup_epoch", type=int, default=30, help="Epoch to start physics loss")
    parser.add_argument("--rampup_epoch", type=int, default=100, help="Epoch to reach full physics weights")
    parser.add_argument("--w_grad", type=float, default=0.1, help="Target weight for Gradient Loss")
    
    # Spectral TKE Loss (Enabled for better high-frequency details)
    parser.add_argument("--w_spec", type=float, default=0.5,
                        help="Weight for SpectralTKELoss (0.0=disabled, recommend 0.5-1.0)")
    parser.add_argument("--lambda_spec", type=float, default=0.5,
                        help="Weight for SpectralTKELoss (0.0=disabled, recommend 0.5-1.0)")
    parser.add_argument("--k_low",       type=float, default=30.0,
                        help="Low-wavenumber boundary for spectral weighting")
    parser.add_argument("--k_high",      type=float, default=100.0,
                        help="High-wavenumber boundary for spectral weighting")
    parser.add_argument("--spec_alpha",  type=float, default=0.01,
                        help="Enstrophy penalty coefficient alpha for k>k_high region")
    parser.add_argument("--spec_w_low",  type=float, default=10.0,
                        help="Weight for low-wavenumber (energy-containing) region")

    # Scan Type (Ablation study ready)
    parser.add_argument("--scan_type", type=str, default='bimamba_z_order',
                        choices=['bimamba_z_order', 'bimamba_hilbert', 'bidirectional', 'forward'],
                        help="3D sequence scan type for Mamba blocks")

    # Resume / Checkpoint
    parser.add_argument("--d_state", type=int, default=16, help="Mamba state dimension")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    
    # Validation & Early Stopping
    parser.add_argument("--val_freq", type=int, default=5, help="Validation frequency in epochs")
    parser.add_argument("--early_stop_patience", type=int, default=20, help="Early stopping patience")

    return parser.parse_args()

def main():
    args = get_args()
    
    # Setup Device & Distributed
    is_ddp = False
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        is_ddp = True
        
    if args.independent:
        is_ddp = False 
        device_id = 0
        if "LOCAL_RANK" in os.environ:
             device_id = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
        rank = 0
        world_size = 1
        print(f"Running in INDEPENDENT mode on device {device}")
    elif is_ddp:
        ddp_setup()
        rank = get_rank()
        world_size = get_world_size()
        device_id = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{device_id}")
        print(f"Running in DDP mode: Rank {rank}/{world_size}")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Running in SINGLE GPU mode on {device}")

    # Create Output Dir
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        # Save config
        with open(os.path.join(args.output_dir, "config.yaml"), 'w') as f:
            yaml.dump(vars(args), f)

    # --- Dataset & Loader ---
    if len(args.crop_size) == 1:
        patch_crop = (args.crop_size[0], args.crop_size[0], args.crop_size[0])
    else:
        patch_crop = tuple(args.crop_size)
        
    dataset = PDEBenchCFDDataset3D(
        file_path=args.data_path,
        time_step=1,
        stride=args.stride,
        patch_size=patch_crop,
        padding_mode='circular',
        boundary_condition='mask'
    )
    
    if is_ddp:
        sampler = DistributedSampler(dataset)
    else:
        sampler = None
        
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True
    )
    
    # --- Validation Dataset (for checkpoint selection) ---
    val_dataset = PDEBenchCFDDataset3D(
        file_path=args.data_path,
        time_step=1,
        stride=args.stride,
        patch_size=(96, 96, 96),  # Larger patch for better evaluation
        padding_mode='circular',
        boundary_condition='mask',
        max_samples=5  # Validate on first 5 samples
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # --- Model ---
    in_chans = 9 
    
    model = GeoMamba3D(
        in_chans=in_chans,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depths=args.depths,
        d_state=args.d_state,
        use_checkpoint=not args.no_checkpoint,
        scan_type=args.scan_type,
        hard_constraint=args.hard_constraint
    ).to(device)
    
    if is_ddp:
        model = DDP(model, device_ids=[device_id])
        
    # --- Optimizer & Loss ---
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # LR Scheduler with Warm Restarts
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=args.warmup_epoch, T_mult=3, eta_min=1e-6)
    
    scaler = GradScaler('cuda', enabled=(torch.cuda.is_available() and not args.no_amp))
    
    criterion_phy = PhysicsLoss(
        dt=0.05,
        grid_step=1.0/patch_crop[0],
        padding_mode='circular',
        w_cont=args.w_cont,
        w_mom=args.w_mom,
        w_pres=args.w_pres
    ).to(device)

    criterion_spec = SpectralTKELoss(
        lambda_spec=1.0, # Handled manually in loop with args.lambda_spec/w_spec
        k_low=args.k_low,
        k_high=args.k_high,
        w_low=args.spec_w_low,
        alpha=args.spec_alpha,
    ).to(device)

    criterion_mse = nn.MSELoss()
    
    # --- Resume Logic ---
    start_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            if rank == 0: print(f"Loading checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                optimizer_state = checkpoint.get('optimizer_state_dict', None)
                scheduler_state = checkpoint.get('scheduler_state_dict', None)
                if 'epoch' in checkpoint:
                    start_epoch = checkpoint['epoch'] + 1
            else:
                if rank == 0: print("Detected legacy checkpoint format. Optimizer state will be reset.")
                state_dict = checkpoint
                optimizer_state = None
                scheduler_state = None
                try:
                    base = os.path.basename(args.resume)
                    epoch_str = base.split('_')[-1].split('.')[0]
                    start_epoch = int(epoch_str) + 1
                except Exception:
                    if rank == 0: print("Warning: Could not infer epoch from filename, starting from 0")
                    start_epoch = 0

            try:
                if is_ddp:
                    model.module.load_state_dict(state_dict)
                else:
                    new_state_dict = {}
                    for k, v in state_dict.items():
                        if k.startswith('module.'):
                            new_state_dict[k[7:]] = v
                        else:
                            new_state_dict[k] = v
                    model.load_state_dict(new_state_dict)
            except Exception as e:
                if rank == 0: print(f"Error loading state dict: {e}")
                raise e

            if optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
            if scheduler_state is not None:
                scheduler.load_state_dict(scheduler_state)
                
            if rank == 0: print(f"Resumed from epoch {start_epoch}")
        else:
            if rank == 0: print(f"Checkpoint not found: {args.resume}")

    # --- Training Loop ---
    if rank == 0:
        print(f"Start training... From Epoch: {start_epoch} to {args.epochs}, Accum Steps: {args.accum_steps}")
        
    # Check BF16 support
    if not args.no_amp and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        if rank == 0: print("Using BF16 for AMP training.")
    elif not args.no_amp and torch.cuda.is_available():
        amp_dtype = torch.float16
        if rank == 0: print("Using FP16 for AMP training.")
    else:
        amp_dtype = torch.float32
        if rank == 0: print("AMP disabled. Using FP32.")
    
    # Best model tracking
    best_val_loss = float('inf')
    best_epoch = -1
    patience_counter = 0
    
    for epoch in range(start_epoch, args.epochs):
        # 显式清理缓存，防止显存碎片累积
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        if is_ddp:
            sampler.set_epoch(epoch)
            
        model.train()
        
        # Curriculum Learning Scheduler
        apply_physics_loss = False
        apply_gradient_loss = False
        current_w_phy = 0.0
        current_w_grad = 0.0
        
        if epoch < args.warmup_epoch:
            mode_str = "Phase 1 (Data Driven)"
            apply_physics_loss = False
            apply_gradient_loss = False
        elif epoch < args.rampup_epoch:
            mode_str = "Phase 2 (Physics Warmup)"
            apply_physics_loss = True
            apply_gradient_loss = False
            progress = (epoch - args.warmup_epoch) / (args.rampup_epoch - args.warmup_epoch)
            current_w_phy = progress
            criterion_phy.w_cont = args.w_cont * current_w_phy
            criterion_phy.w_mom = args.w_mom * current_w_phy
            criterion_phy.w_pres = args.w_pres * current_w_phy
        else:
            mode_str = "Phase 3 (Full Physics + Gradient)"
            apply_physics_loss = True
            apply_gradient_loss = True
            current_w_phy = 1.0
            current_w_grad = args.w_grad
            criterion_phy.w_cont = args.w_cont
            criterion_phy.w_mom = args.w_mom
            criterion_phy.w_pres = args.w_pres

        if rank == 0:
            print(f"Epoch {epoch}: {mode_str} | Phy Scale: {current_w_phy:.2f}, Grad Weight: {current_w_grad:.2f}")

        epoch_loss = 0.0
        optimizer.zero_grad()
        
        for step, (inputs, targets) in enumerate(dataloader):
            # 数值稳定性：检查输入数据
            if torch.isnan(inputs).any() or torch.isinf(inputs).any():
                if rank == 0: print(f"Warning: NaN/Inf detected in inputs at step {step}")
                inputs = torch.nan_to_num(inputs, nan=0.0, posinf=1.0, neginf=-1.0)
                
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            bc_mask = inputs[:, -1:, :, :, :]
            
            with autocast('cuda', enabled=(torch.cuda.is_available() and not args.no_amp), dtype=amp_dtype):
                preds = model(inputs, mask=bc_mask)
                
                # 检查模型输出
                if torch.isnan(preds).any():
                    if rank == 0: print(f"Warning: NaN detected in model predictions at step {step}")
                    preds = torch.nan_to_num(preds, nan=0.0)
                
                preds_f32 = preds.float()
                targets_f32 = targets.float()
                inputs_f32 = inputs[:, :5].float()
                
                loss_rho = criterion_mse(preds_f32[:, 0], targets_f32[:, 0])
                loss_others = criterion_mse(preds_f32[:, 1:], targets_f32[:, 1:])
                loss_mse = args.w_data * (args.w_rho * loss_rho + loss_others)
                
                preds_phys = dataset.denormalize(preds_f32)
                prev_state_phys = dataset.denormalize(inputs_f32[:, :5])
                targets_phys = dataset.denormalize(targets_f32)
                
                if apply_physics_loss:
                    loss_phy = criterion_phy(preds_phys, prev_state_phys, mask=bc_mask, target_v=targets_phys, w_grad=current_w_grad)
                else:
                    loss_phy = torch.tensor(0.0, device=device)

                if args.lambda_spec > 0.0 or args.w_spec > 0.0:
                    effective_lambda = max(args.lambda_spec, args.w_spec)
                    loss_spec = criterion_spec(preds_f32, targets_f32) * effective_lambda
                else:
                    loss_spec = torch.tensor(0.0, device=device)

                loss = loss_mse + loss_phy + loss_spec
                loss = loss / args.accum_steps
                
            scaler.scale(loss).backward()
            
            if (step + 1) % args.accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
            epoch_loss += loss.item() * args.accum_steps
            
            if rank == 0:
                print(f"Epoch {epoch} Step {step} Loss: {loss.item() * args.accum_steps:.6f}")
                # 强制刷新 stdout 缓存
                import sys
                sys.stdout.flush()
                
        scheduler.step()
        
        # --- Validation Loop (every val_freq epochs) ---
        if rank == 0 and epoch % args.val_freq == 0:
            model.eval()
            val_loss_total = 0.0
            val_mse_loss = 0.0
            val_phy_loss = 0.0
            val_spec_loss = 0.0
            num_val_batches = 0
            
            with torch.no_grad():
                for val_inputs, val_targets in val_loader:
                    val_inputs = val_inputs.to(device, non_blocking=True)
                    val_targets = val_targets.to(device, non_blocking=True)
                    val_bc_mask = val_inputs[:, -1:, :, :, :]
                    
                    val_preds = model(val_inputs, mask=val_bc_mask)
                    val_preds_f32 = val_preds.float()
                    val_targets_f32 = val_targets.float()
                    
                    val_loss_rho = criterion_mse(val_preds_f32[:, 0], val_targets_f32[:, 0])
                    val_loss_others = criterion_mse(val_preds_f32[:, 1:], val_targets_f32[:, 1:])
                    val_mse = args.w_data * (args.w_rho * val_loss_rho + val_loss_others)
                    
                    val_preds_phys = dataset.denormalize(val_preds_f32)
                    val_prev_phys = dataset.denormalize(val_inputs[:, :5].float())
                    val_targets_phys = dataset.denormalize(val_targets_f32)
                    
                    val_phy = criterion_phy(val_preds_phys, val_prev_phys, mask=val_bc_mask, target_v=val_targets_phys, w_grad=0.0)
                    val_spectral = criterion_spec(val_preds_f32, val_targets_f32) if args.lambda_spec > 0.0 else torch.tensor(0.0, device=device)
                    
                    val_total = val_mse + val_phy + val_spectral
                    
                    val_loss_total += val_total.item()
                    val_mse_loss += val_mse.item()
                    val_phy_loss += val_phy.item()
                    val_spec_loss += val_spectral.item()
                    num_val_batches += 1
            
            avg_val_loss = val_loss_total / max(num_val_batches, 1)
            avg_val_mse = val_mse_loss / max(num_val_batches, 1)
            avg_val_phy = val_phy_loss / max(num_val_batches, 1)
            avg_val_spec = val_spec_loss / max(num_val_batches, 1)
            
            print(f"  Validation | Total: {avg_val_loss:.6f} | MSE: {avg_val_mse:.6f} | Phy: {avg_val_phy:.6f} | Spec: {avg_val_spec:.6f}")
            
            # Save best checkpoint based on validation loss
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch
                patience_counter = 0
                
                checkpoint_dict = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict() if is_ddp else model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_loss': avg_val_loss,
                    'train_loss': epoch_loss / len(dataloader),
                }
                
                best_ckpt_path = os.path.join(args.output_dir, 'checkpoint_best.pth')
                torch.save(checkpoint_dict, best_ckpt_path)
                
                best_loss_file = os.path.join(args.output_dir, 'best_checkpoint.txt')
                with open(best_loss_file, 'w') as f:
                    f.write(f'best_epoch: {best_epoch}\n')
                    f.write(f'best_val_loss: {best_val_loss:.6f}\n')
                    f.write(f'best_train_loss: {epoch_loss / len(dataloader):.6f}\n')
                
                print(f"  ✓ New best checkpoint (Epoch {best_epoch}, Val Loss: {best_val_loss:.6f})")
            else:
                patience_counter += 1
                if patience_counter >= args.early_stop_patience:
                    print(f"  Early stopping (no improvement for {args.early_stop_patience} validations)")
                    break
        
        if rank == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch} Done. Avg Train Loss: {epoch_loss / len(dataloader):.6f}, LR: {current_lr:.2e}")
            
            # Save checkpoint (ONLY SAVE BEST)
            if not args.no_checkpoint:
                checkpoint_dict = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict() if is_ddp else model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': epoch_loss / len(dataloader),
                }
                
                # Delete all regular checkpoints (keep ONLY the best one)
                all_ckpts = [f for f in os.listdir(args.output_dir) 
                            if f.startswith("checkpoint_") and f.endswith(".pth") 
                            and f != 'checkpoint_best.pth']
                
                for ckpt in all_ckpts:
                    ckpt_path = os.path.join(args.output_dir, ckpt)
                    try:
                        os.remove(ckpt_path)
                        print(f"  Deleted checkpoint: {ckpt} (keeping only best)")
                    except Exception as e:
                        print(f"  Warning: Could not delete {ckpt}: {e}")

    # Cleaning up DDP
    if is_ddp:
        destroy_process_group()

if __name__ == "__main__":
    main()
