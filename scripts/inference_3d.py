
import os
import sys
import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add src to path so that 'models' can be imported as a top-level package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from models.geomamba_3d import GeoMamba3D
from data.dataset import PDEBenchCFDDataset3D

def get_args():
    parser = argparse.ArgumentParser(description='3D CFD Inference and Visualization')
    parser.add_argument('--config', type=str, required=True, help='Path to config.yaml')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./inference_results', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--sample_idx', type=int, default=0, help='Index of sample to visualize')
    parser.add_argument('--stride', type=int, default=1, help='Data stride')
    return parser.parse_args()

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def sliding_window_inference(model, input_tensor, patch_size, overlap=0.5):
    """
    Perform sliding window inference on a large 3D tensor.
    Args:
        model: Trained model
        input_tensor: Full input tensor (B, C, D, H, W)
        patch_size: Tuple (pd, ph, pw)
        overlap: Overlap ratio (0 to 1)
    Returns:
        output_tensor: Reconstructed output tensor
    """
    B, C, D, H, W = input_tensor.shape
    pd, ph, pw = patch_size
    stride_d = int(pd * (1 - overlap))
    stride_h = int(ph * (1 - overlap))
    stride_w = int(pw * (1 - overlap))
    
    # Output channels: 5 (rho, u, v, w, p)
    out_C = 5
    output_tensor = torch.zeros((B, out_C, D, H, W), device=input_tensor.device)
    count_tensor = torch.zeros((B, out_C, D, H, W), device=input_tensor.device)
    
    # Grid steps
    d_steps = (D - pd) // stride_d + 1
    h_steps = (H - ph) // stride_h + 1
    w_steps = (W - pw) // stride_w + 1
    
    # Handle edges if not perfectly divisible
    if (D - pd) % stride_d != 0: d_steps += 1
    if (H - ph) % stride_h != 0: h_steps += 1
    if (W - pw) % stride_w != 0: w_steps += 1

    model.eval()
    with torch.no_grad():
        for d in range(d_steps):
            for h in range(h_steps):
                for w in range(w_steps):
                    # Calculate start/end indices
                    d_start = min(d * stride_d, D - pd)
                    h_start = min(h * stride_h, H - ph)
                    w_start = min(w * stride_w, W - pw)
                    
                    d_end = d_start + pd
                    h_end = h_start + ph
                    w_end = w_start + pw
                    
                    # Extract patch
                    patch = input_tensor[:, :, d_start:d_end, h_start:h_end, w_start:w_end]
                    
                    # Inference
                    pred = model(patch)
                    
                    # Accumulate
                    output_tensor[:, :, d_start:d_end, h_start:h_end, w_start:w_end] += pred
                    count_tensor[:, :, d_start:d_end, h_start:h_end, w_start:w_end] += 1.0
                    
    # Average overlapping regions
    output_tensor /= count_tensor
    return output_tensor

def visualize_slices(pred, target, output_dir, idx):
    """
    Visualize center slices for Density (rho) and Velocity Magnitude.
    Args:
        pred: (C, D, H, W)
        target: (C, D, H, W)
    """
    # Channels: 0:rho, 1:u, 2:v, 3:w, 4:p
    C, D, H, W = pred.shape
    
    # Center slices
    d_mid, h_mid, w_mid = D // 2, H // 2, W // 2
    
    # Variables to plot
    vars_map = {
        'Density': 0,
        'Pressure': 4,
        'Vel_X': 1
    }
    
    for var_name, ch_idx in vars_map.items():
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        plt.suptitle(f'{var_name} Slices (Top: GT, Bottom: Pred)')
        
        # Ground Truth
        im1 = axes[0, 0].imshow(target[ch_idx, d_mid, :, :], cmap='jet')
        axes[0, 0].set_title('YZ Plane (x=mid)')
        plt.colorbar(im1, ax=axes[0, 0])
        
        im2 = axes[0, 1].imshow(target[ch_idx, :, h_mid, :], cmap='jet')
        axes[0, 1].set_title('XZ Plane (y=mid)')
        plt.colorbar(im2, ax=axes[0, 1])
        
        im3 = axes[0, 2].imshow(target[ch_idx, :, :, w_mid], cmap='jet')
        axes[0, 2].set_title('XY Plane (z=mid)')
        plt.colorbar(im3, ax=axes[0, 2])
        
        # Prediction
        im4 = axes[1, 0].imshow(pred[ch_idx, d_mid, :, :], cmap='jet')
        axes[1, 0].set_title('YZ Plane (x=mid)')
        plt.colorbar(im4, ax=axes[1, 0])
        
        im5 = axes[1, 1].imshow(pred[ch_idx, :, h_mid, :], cmap='jet')
        axes[1, 1].set_title('XZ Plane (y=mid)')
        plt.colorbar(im5, ax=axes[1, 1])
        
        im6 = axes[1, 2].imshow(pred[ch_idx, :, :, w_mid], cmap='jet')
        axes[1, 2].set_title('XY Plane (z=mid)')
        plt.colorbar(im6, ax=axes[1, 2])
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{var_name}_slice_sample_{idx}.png'))
        plt.close()

def main():
    args = get_args()
    config = load_config(args.config)
    
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Dataset (Full Field)
    print("Loading Dataset...")
    dataset = PDEBenchCFDDataset3D(
        file_path=config['data_path'],
        time_step=1,
        stride=args.stride,
        patch_size=None, # Not used for full field retrieval
        padding_mode='circular',
        boundary_condition='mask'
    )
    
    # Get one sample (full field)
    # Note: PDEBenchCFDDataset3D.__getitem__ does random cropping by default.
    # We need a method to get the full field.
    # Fortunately, I saw get_full_field method in dataset.py earlier.
    input_tensor, target_tensor = dataset.get_full_field(args.sample_idx)
    
    # Add batch dimension
    input_tensor = input_tensor.unsqueeze(0).to(device) # (1, C_in, D, H, W)
    target_tensor = target_tensor.unsqueeze(0).to(device) # (1, C_out, D, H, W)
    
    print(f"Input Shape: {input_tensor.shape}")
    print(f"Target Shape: {target_tensor.shape}")
    
    # 2. Model
    print("Loading Model...")
    # Infer input channels from data
    in_chans = input_tensor.shape[1]
    
    patch_size = tuple(config['crop_size']) if isinstance(config['crop_size'], list) else (config['crop_size'],)*3
    
    model = GeoMamba3D(
        in_chans=in_chans,
        patch_size=config['patch_size'],
        embed_dim=config['embed_dim'],
        depths=config['depths'],
        use_checkpoint=False, # No checkpointing for inference
        scan_type='bimamba_z_order',
        hard_constraint=config.get('hard_constraint', False)
    ).to(device)
    
    # Load weights
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Check if checkpoint is a dict with 'model' key or just the state_dict
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    
    # Handle DDP state dict (remove 'module.' prefix)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.eval()
    print("Model loaded successfully.")
    
    # 3. Inference
    print("Starting Inference (Sliding Window)...")
    with torch.no_grad():
        # Use crop_size from config for patch size
        pred_tensor = sliding_window_inference(model, input_tensor, patch_size=patch_size, overlap=0.25)
        
    # Denormalize for physical metrics and visualization
    pred_phys = dataset.denormalize(pred_tensor)
    target_phys = dataset.denormalize(target_tensor)
        
    # 4. Metrics (Physical)
    mse = torch.mean((pred_phys - target_phys)**2)
    rmse = torch.sqrt(mse)
    # Normalized RMSE per channel (Relative to range)
    nrmse_list = []
    for c in range(5):
        range_val = target_phys[0, c].max() - target_phys[0, c].min()
        rmse_c = torch.sqrt(torch.mean((pred_phys[0, c] - target_phys[0, c])**2))
        nrmse_c = rmse_c / (range_val + 1e-8)
        nrmse_list.append(nrmse_c.item())
        
    print(f"Overall MSE: {mse.item():.6f}")
    print(f"Overall RMSE: {rmse.item():.6f}")
    print(f"nRMSE per channel (rho, u, v, w, p): {[f'{x:.4f}' for x in nrmse_list]}")
    
    # 5. Visualization
    print("Visualizing...")
    visualize_slices(pred_phys[0].cpu(), target_phys[0].cpu(), args.output_dir, args.sample_idx)
    print(f"Visualization saved to {args.output_dir}")

if __name__ == "__main__":
    main()
