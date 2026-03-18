import torch
import time
import sys
import os
import psutil

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from models.geomamba_3d import GeoMamba3D

def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # MB

def benchmark():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Benchmarking on {device}")
    
    # Config
    B = 1
    C = 5
    D, H, W = 128, 128, 128
    patch_size = 4
    embed_dim = 96
    depths = [2, 2, 2, 2]
    
    print(f"Input Shape: [{B}, {C}, {D}, {H}, {W}]")
    print(f"Model Config: Patch={patch_size}, Embed={embed_dim}, Depths={depths}")
    
    # Model
    model = GeoMamba3D(in_chans=C, patch_size=patch_size, embed_dim=embed_dim, depths=depths, scan_type='z_order').to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Input
    x = torch.randn(B, C, D, H, W).to(device)
    target = torch.randn(B, D//patch_size, H//patch_size, W//patch_size, embed_dim).to(device) # Mock target for loss
    
    # Warmup
    warmup_steps = 5
    run_steps = 10
    if device.type == 'cpu':
        print("Warning: Running on CPU. Reducing steps to avoid timeout.")
        warmup_steps = 1
        run_steps = 1

    print("Warming up...")
    for _ in range(warmup_steps):
        out = model(x)
        loss = out.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    # Reset stats
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    
    start_time = time.time()
    
    print(f"Running {run_steps} steps...")
    for i in range(run_steps):
        out = model(x)
        loss = out.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024 # MB
    else:
        peak_mem = get_memory_usage() # Approximate
        
    end_time = time.time()
    avg_time = (end_time - start_time) / run_steps
    
    print("\n--- Benchmark Results ---")
    print(f"Average Step Time: {avg_time:.4f} s")
    if torch.cuda.is_available():
        print(f"Peak GPU Memory: {peak_mem:.2f} MB")
    else:
        print(f"CPU Memory Usage (RSS): {peak_mem:.2f} MB (Approx)")

if __name__ == '__main__':
    benchmark()
