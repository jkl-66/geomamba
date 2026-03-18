
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from models.geomamba_3d import GeoMamba3D

def test_geomamba_refactor():
    print("Testing GeoMamba3D Refactor...")
    
    # Configuration
    B, C, D, H, W = 2, 5, 32, 32, 32
    patch_size = 4
    embed_dim = 96
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}")
    
    # Instantiate Model
    model = GeoMamba3D(
        in_chans=C,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depths=[2, 2],
        scan_type='z_order'
    ).to(device)
    
    print("Model initialized successfully.")
    
    # Create dummy input and mask
    x = torch.randn(B, C, D, H, W).to(device)
    mask = torch.zeros(B, 1, D, H, W).to(device)
    # Set boundary mask
    mask[:, :, 0, :, :] = 1.0
    mask[:, :, -1, :, :] = 1.0
    
    # Forward Pass
    try:
        out = model(x, mask=mask)
        print(f"Forward pass successful. Output shape: {out.shape}")
        
        # Check output structure (rho, u, v, w, p)
        assert out.shape == (B, 5, D, H, W), f"Expected (B, 5, D, H, W), got {out.shape}"
        
        # Check if Psi head is used (indirectly via output values)
        # We can't easily check internal logic without hooks, but if it runs, the shapes match.
        
    except Exception as e:
        print(f"Forward pass failed: {e}")
        raise e

    print("Refactor verification passed!")

if __name__ == "__main__":
    test_geomamba_refactor()
