# GeoMamba-Flow 3D Refactoring

This repository contains the refactored **3D CFD Solver / Surrogate Model** based on GeoMamba.

## Key Features

1.  **Native 3D Data Structure**:
    -   Tensors: `(B, C, D, H, W)`
    -   Channels: `[rho, u, v, w, p]` + `[grid_x, grid_y, grid_z]` + `[mask]`
    -   Boundary Conditions: Circular Padding (Periodic) & Dirichlet Masks.

2.  **3D Geometric Mamba Architecture**:
    -   **3D Patch Embedding**: Voxel to Token mapping.
    -   **Z-Order Curve Scanning**: Preserves 3D spatial locality better than simple flattening.
    -   **Hardware-Aware**: Uses Official Mamba (CUDA) if available, falls back to CPU implementation.

3.  **Physics-Informed Losses**:
    -   **Spectral Loss**: `|| FFT3d(Pred) - FFT3d(GT) ||^2` for Turbulence Energy Spectrum.
    -   **PDE Residuals**: Continuity & Momentum equations on structured grids.

## Installation

```bash
pip install torch numpy h5py einops
# Optional: Mamba (Linux only, CUDA required for speed)
pip install mamba-ssm
```

## Usage

### Training

```python
from data.dataset import PDEBenchCFDDataset3D
from models.geomamba_3d import GeoMamba3D
from models.flow import PhysicsLoss, SpectralLoss3D

# Dataset
dataset = PDEBenchCFDDataset3D(
    file_path='data/3D_CFD/...hdf5',
    patch_size=(32, 32, 32),
    padding_mode='circular',
    boundary_condition='mask'
)

# Model
model = GeoMamba3D(
    in_chans=5+3, # 5 physical + 3 grid
    patch_size=4,
    embed_dim=96,
    depths=[2, 2, 2, 2],
    scan_type='z_order'
)

# Loss
loss_phy = PhysicsLoss(lambda_phy=0.1, grid_step=1.0/128)
loss_spec = SpectralLoss3D(lambda_spec=0.1)

# Forward
pred = model(input_tensor)
loss = loss_phy(pred) + loss_spec(pred, target)
loss.backward()
```

### Benchmarking

Run the benchmark script to check memory usage and latency for 128^3 inputs:

```bash
python scripts/benchmark_3d.py
```

### Testing

Verify 2D/3D consistency and shapes:

```bash
python tests/test_3d_consistency.py
```

## Performance Note

-   **Gradient Checkpointing**: Recommended for `D, H, W >= 128`.
-   **Z-Order Scan**: Adds slight overhead but improves convergence for 3D turbulence.
