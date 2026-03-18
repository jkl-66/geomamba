import os
import torch
import argparse
import lightning as L
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor

from src.data.dataset import SyntheticMeshDataset, PDEBenchCFDDataset, MockPDEBenchCFDDataset
from src.training.system import GeoMambaFlow

from lightning.pytorch.utilities import rank_zero_only
from lightning.pytorch.strategies import DDPStrategy

@rank_zero_only
def rank_zero_print(*args, **kwargs):
    print(*args, **kwargs)

def main(args):
    # Set seed
    L.seed_everything(args.seed)
    
    # Set float32 matmul precision
    torch.set_float32_matmul_precision('high')
    
    # 1. Data
    if args.dataset_type == 'synthetic':
        print(f"Generating synthetic dataset with {args.num_samples} samples...")
        dataset = SyntheticMeshDataset(
            num_samples=args.num_samples, 
            num_points=args.num_points
        )
        input_dim = 3 # coords as features
    elif args.dataset_type == 'pdebench_mock':
        print(f"Using Mock PDEBench CFD dataset...")
        dataset = MockPDEBenchCFDDataset(
            num_samples=args.num_samples,
            resolution=args.resolution
        )
        input_dim = 4 # rho, u, v, p
    elif args.dataset_type == 'pdebench':
        print(f"Loading PDEBench CFD dataset from {args.data_path} (stride={args.stride})...")
        dataset = PDEBenchCFDDataset(
            file_path=args.data_path,
            time_step=args.time_step,
            max_samples=args.num_samples,
            stride=args.stride
        )
        input_dim = 4 # rho, u, v, p
    else:
        raise ValueError(f"Unknown dataset type: {args.dataset_type}")
    
    # 8:1:1 split for Train/Val/Test
    n_total = len(dataset)
    n_test = max(1, int(0.1 * n_total))
    n_val = max(1, int(0.1 * n_total))
    n_train = n_total - n_test - n_val
    
    train_ds, val_ds, test_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val, n_test], 
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    print(f"Dataset split: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=False
    )
    test_loader = DataLoader(
        test_ds, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=False
    )
    
    # 2. Model
    print("Initializing GeoMambaFlow model...")
    stats = getattr(dataset, 'stats', None)
    model = GeoMambaFlow(
        lr=args.lr,
        input_dim=input_dim, 
        output_dim=input_dim,
        d_model=args.d_model,
        n_layers=args.n_layers,
        stats=stats,
        lambda_phy=args.lambda_phy
    )
    
    # 3. Trainer
    checkpoint_callback = ModelCheckpoint(
        monitor='val/loss',
        dirpath='checkpoints',
        filename='geomamba-{epoch:02d}-{val_loss:.2f}',
        save_top_k=3,
        mode='min',
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    # Configure strategy
    if args.devices > 1:
        # Explicitly set find_unused_parameters=True to avoid deadlock
        # static_graph=True removed to rule out potential hang causes during initialization
        strategy = DDPStrategy(find_unused_parameters=True)
    else:
        strategy = 'auto'

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=args.devices,
        strategy=strategy,
        callbacks=[checkpoint_callback, lr_monitor],
        check_val_every_n_epoch=1,
        log_every_n_steps=10,
        # Revert to FP32 to guarantee physical precision
        # precision='bf16-mixed', 
    )
    
    # Compile model for PyTorch 2.0 acceleration
    # try:
    #     print("Compiling model with torch.compile...")
    #     model = torch.compile(model)
    # except Exception as e:
    #     print(f"Warning: torch.compile failed: {e}. Training without compilation.")

    print("Starting training...")
    
    trainer.fit(model, train_loader, val_loader, ckpt_path=args.ckpt_path)
    
    # 5. Test
    rank_zero_print("Starting testing...")
    trainer.test(model, test_loader)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GeoMamba Flow")
    
    # Data args
    parser.add_argument('--dataset_type', type=str, default='synthetic', choices=['synthetic', 'pdebench', 'pdebench_mock'])
    parser.add_argument('--data_path', type=str, default='dataset/2D_CFD_Rand_M0.1_Eta0.1_Zeta0.1_periodic_128_Train.hdf5')
    parser.add_argument('--time_step', type=int, default=1)
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples to use')
    parser.add_argument('--num_points', type=int, default=1024, help='Number of points per mesh')
    parser.add_argument('--resolution', type=int, default=64, help='Grid resolution for mock data')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--stride', type=int, default=1, help='Grid downsampling factor')
    
    # Model args
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_layers', type=int, default=4)
    parser.add_argument('--d_state', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lambda_phy', type=float, default=0.1, help='Weight for physics loss')
    
    # Training args
    parser.add_argument('--max_epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint to resume training')
    parser.add_argument('--devices', type=int, default=1, help='Number of GPUs to use')
    
    args = parser.parse_args()
    main(args)
