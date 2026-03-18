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

from models.fno_3d import FNO3d
from models.flow import PhysicsLoss, SpectralLoss3D
from data.dataset import PDEBenchCFDDataset3D

def ddp_setup():
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def get_args():
    parser = argparse.ArgumentParser(description="FNO 3D Baseline Training")
    parser.add_argument("--data_path", type=str, required=True, help="Path to HDF5 data")
    parser.add_argument("--output_dir", type=str, default="./checkpoints_fno", help="Output directory")
    
    # Training Config
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size per GPU")
    parser.add_argument("--accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (FNO usually higher)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    
    # Model Config (FNO)
    parser.add_argument("--fno_modes", type=int, default=12, help="Number of Fourier modes")
    parser.add_argument("--fno_width", type=int, default=32, help="Width of FNO channels")
    
    # Data Config
    parser.add_argument("--crop_size", nargs='+', type=int, default=[64, 64, 64], help="Random crop size (D, H, W)")
    parser.add_argument("--stride", type=int, default=1, help="Data downsampling stride")
    
    # Mode
    parser.add_argument("--independent", action="store_true", help="Run in independent mode (non-DDP)")
    parser.add_argument("--no_amp", action="store_true", help="Disable AMP (use FP32)")
    
    # Physics Loss Weights
    parser.add_argument("--w_cont", type=float, default=1.0, help="Weight for Continuity Equation")
    parser.add_argument("--w_mom", type=float, default=1.0, help="Weight for Momentum Equation")
    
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
    
    # --- Model ---
    # Input channels: 5 (rho, u, v, w, p) + 3 (grid) + 1 (mask) = 9
    in_chans = 9 
    
    model = FNO3d(
        in_chans=in_chans,
        modes1=args.fno_modes,
        modes2=args.fno_modes,
        modes3=args.fno_modes,
        width=args.fno_width
    ).to(device)
    
    if is_ddp:
        model = DDP(model, device_ids=[device_id])
        
    # --- Optimizer & Loss ---
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler('cuda', enabled=(torch.cuda.is_available() and not args.no_amp)) 
    
    criterion_phy = PhysicsLoss(
        lambda_phy=0.1, 
        dt=0.05, 
        grid_step=1.0/patch_crop[0], 
        padding_mode='circular',
        w_cont=args.w_cont,
        w_mom=args.w_mom
    ).to(device)
    
    criterion_mse = nn.MSELoss()
    
    # --- Training Loop ---
    if rank == 0:
        print(f"Start training FNO Baseline... Epochs: {args.epochs}")
        
    if not args.no_amp and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        if rank == 0: print("Using BF16 for AMP training.")
    else:
        amp_dtype = torch.float32 # FNO might prefer FP32, but let's see
        if rank == 0: print("Using FP32/AMP settings.")

    for epoch in range(args.epochs):
        if is_ddp:
            sampler.set_epoch(epoch)
            
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()
        
        for step, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            bc_mask = inputs[:, -1:, :, :, :]
            
            with autocast('cuda', enabled=(torch.cuda.is_available() and not args.no_amp), dtype=amp_dtype):
                preds = model(inputs, mask=bc_mask)
                
                preds_f32 = preds.float()
                targets_f32 = targets.float()
                inputs_f32 = inputs[:, :5].float()
                
                loss_mse = criterion_mse(preds_f32, targets_f32)
                
                preds_phys = dataset.denormalize(preds_f32)
                prev_state_phys = dataset.denormalize(inputs_f32[:, :5])
                
                loss_phy = criterion_phy(preds_phys, prev_state_phys, mask=bc_mask)
                
                loss = loss_mse + loss_phy
                loss = loss / args.accum_steps
                
            scaler.scale(loss).backward()
            
            if (step + 1) % args.accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
            epoch_loss += loss.item() * args.accum_steps
            
            if rank == 0 and step % 10 == 0:
                print(f"Epoch {epoch} Step {step} Loss: {loss.item() * args.accum_steps:.6f}")
                
        if rank == 0:
            print(f"Epoch {epoch} Done. Avg Loss: {epoch_loss / len(dataloader):.6f}")
            if (epoch + 1) % 10 == 0:
                torch.save(model.state_dict(), os.path.join(args.output_dir, f"checkpoint_{epoch}.pth"))

    if is_ddp:
        destroy_process_group()

if __name__ == "__main__":
    main()
