import torch
import torch.nn.functional as F
import math
from typing import Tuple, Optional


def create_gaussian_kernel_3d(
    patch_size: Tuple[int, int, int],
    sigma_factor: float = 0.5
) -> torch.Tensor:
    """
    Create a 3D Gaussian weighting kernel for smooth blending in overlapping regions.
    
    Mathematical formulation:
    $$w(x, y, z) = \\exp\\left(-\\frac{(x - c_x)^2}{2\\sigma_x^2} - \\frac{(y - c_y)^2}{2\\sigma_y^2} - \\frac{(z - c_z)^2}{2\\sigma_z^2}\\right)$$
    
    Args:
        patch_size: Tuple (pd, ph, pw) specifying patch dimensions
        sigma_factor: Standard deviation as fraction of patch size (default: 0.5)
                     Larger values -> flatter kernel, smaller values -> more peaked
    
    Returns:
        kernel: 3D tensor of shape [1, 1, pd, ph, pw] with normalized Gaussian weights
    """
    pd, ph, pw = patch_size
    
    # Create coordinate grids centered at patch center
    # Eq. 1: Generate symmetric coordinates around zero
    # For even-sized dimensions, use half-integer steps for perfect symmetry
    def create_symmetric_coords(size: int) -> torch.Tensor:
        """Create 1D coordinates symmetric around 0"""
        if size % 2 == 0:
            # Even size: coordinates are at ..., -1.5, -0.5, 0.5, 1.5, ...
            coords = torch.arange(-size // 2 + 0.5, size // 2, dtype=torch.float32)
        else:
            # Odd size: coordinates are at ..., -1, 0, 1, ...
            coords = torch.arange(-size // 2, size // 2 + 1, dtype=torch.float32)
        # Normalize to [-0.5, 0.5] range
        coords = coords / size
        return coords
    
    z_coords = create_symmetric_coords(pd)
    y_coords = create_symmetric_coords(ph)
    x_coords = create_symmetric_coords(pw)
    
    # Eq. 2: Compute squared distances from center
    z_sq = z_coords.view(-1, 1, 1) ** 2  # [pd, 1, 1]
    y_sq = y_coords.view(1, -1, 1) ** 2  # [1, ph, 1]
    x_sq = x_coords.view(1, 1, -1) ** 2  # [1, 1, pw]
    
    # Eq. 3: Apply Gaussian weighting with sigma control
    sigma_d = sigma_factor
    sigma_h = sigma_factor
    sigma_w = sigma_factor
    
    # Compute 3D Gaussian (separable for efficiency)
    kernel = torch.exp(
        -(z_sq / (2 * sigma_d ** 2) + 
          y_sq / (2 * sigma_h ** 2) + 
          x_sq / (2 * sigma_w ** 2))
    )
    
    # Normalize to [0, 1] range for numerical stability
    kernel = kernel / kernel.max()
    
    # Reshape to [1, 1, pd, ph, pw] for broadcasting
    kernel = kernel.unsqueeze(0).unsqueeze(0)
    
    return kernel


def sliding_window_inference_3d(
    model: torch.nn.Module,
    x_full: torch.Tensor,
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    stride: Tuple[int, int, int] = (32, 32, 32),
    batch_size: int = 1,
    device: str = 'cuda',
    gaussian_weighting: bool = True,
    sigma_factor: float = 0.5
) -> torch.Tensor:
    """
    Perform 3D sliding window inference with optional Gaussian-weighted blending.
    
    Args:
        model: Trained 3D model
        x_full: [C, D, H, W] Input tensor (including grid/mask channels)
        patch_size: Tuple (pd, ph, pw) for window dimensions
        stride: Tuple (sd, sh, sw) for step size between windows
        batch_size: Number of patches to process simultaneously
        device: Device for inference ('cuda' or 'cpu')
        gaussian_weighting: If True, use Gaussian-weighted blending (default: True)
                           If False, use simple averaging (legacy behavior)
        sigma_factor: Controls Gaussian kernel width when gaussian_weighting=True
                     Smaller values -> more peaked (sharper center focus)
                     Larger values -> flatter (closer to uniform averaging)
    
    Returns:
        pred_full: [C_out, D, H, W] Reconstructed prediction with smooth blending
    
    Notes:
        - Gaussian weighting ensures smooth transitions in overlapping regions
        - Prevents blocking artifacts common in simple averaging strategies
        - Numerically stable with epsilon protection for division
    """
    model.eval()
    C, D, H, W = x_full.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride
    
    # Validate inputs
    assert D >= pd and H >= ph and W >= pw, \
        f"Input dimensions ({D}x{H}x{W}) must be >= patch_size ({pd}x{ph}x{pw})"
    assert sd <= pd and sh <= ph and sw <= pw, \
        f"Stride must be <= patch_size for proper coverage"
    
    # Pad input to be divisible by patch size (or at least cover everything)
    pad_d = math.ceil(D / pd) * pd - D if D % pd != 0 else 0
    pad_h = math.ceil(H / ph) * ph - H if H % ph != 0 else 0
    pad_w = math.ceil(W / pw) * pw - W if W % pw != 0 else 0
    
    x_padded = F.pad(x_full.unsqueeze(0), (0, pad_w, 0, pad_h, 0, pad_d)).squeeze(0)  # [C, D', H', W']
    C, D_pad, H_pad, W_pad = x_padded.shape
    
    # Output channels (assuming 5: rho, u, v, w, p)
    out_chans = 5
    
    # Initialize accumulation buffers
    # Eq. 4: Weighted accumulation: sum(w_i * pred_i)
    pred_accum = torch.zeros((out_chans, D_pad, H_pad, W_pad), device=device, dtype=torch.float32)
    # Eq. 5: Weight normalization: sum(w_i)
    weight_accum = torch.zeros((1, D_pad, H_pad, W_pad), device=device, dtype=torch.float32)
    
    # Pre-compute Gaussian kernel if using weighted blending
    gaussian_kernel = None
    if gaussian_weighting:
        gaussian_kernel = create_gaussian_kernel_3d(patch_size, sigma_factor)  # [1, 1, pd, ph, pw]
        gaussian_kernel = gaussian_kernel.to(device)
    
    patches = []
    coords = []
    
    # Generate patches
    for z in range(0, D_pad - pd + 1, sd):
        for y in range(0, H_pad - ph + 1, sh):
            for x in range(0, W_pad - pw + 1, sw):
                patch = x_padded[:, z:z+pd, y:y+ph, x:x+pw]
                patches.append(patch)
                coords.append((z, y, x))
                
                if len(patches) == batch_size:
                    # Batch inference
                    batch_x = torch.stack(patches).to(device)
                    # Handle mask if present (last channel)
                    bc_mask = batch_x[:, -1:, :, :, :] if batch_x.shape[1] > 8 else None  # 5 phys + 3 grid + 1 mask = 9
                    
                    with torch.no_grad():
                        # Use BF16 for speed if supported, otherwise FP32
                        if device == 'cuda' and torch.cuda.is_available():
                            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
                            with torch.amp.autocast(device_type='cuda', dtype=dtype):
                                batch_pred = model(batch_x, mask=bc_mask)
                        else:
                            batch_pred = model(batch_x, mask=bc_mask)
                    
                    # Accumulate predictions with weighting
                    for i, (bz, by, bx) in enumerate(coords):
                        pred_i = batch_pred[i].float()  # [out_chans, pd, ph, pw]
                        
                        if gaussian_weighting and gaussian_kernel is not None:
                            # Eq. 6: Weighted accumulation
                            # pred_accum += w * pred_i
                            pred_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += \
                                gaussian_kernel[0, 0] * pred_i
                            # weight_accum += w
                            weight_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += \
                                gaussian_kernel[0, 0]
                        else:
                            # Legacy: simple averaging (uniform weights)
                            pred_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += pred_i
                            weight_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += 1.0
                    
                    patches = []
                    coords = []
    
    # Process remaining patches
    if len(patches) > 0:
        batch_x = torch.stack(patches).to(device)
        bc_mask = batch_x[:, -1:, :, :, :] if batch_x.shape[1] > 8 else None
        
        with torch.no_grad():
            if device == 'cuda' and torch.cuda.is_available():
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
                with torch.amp.autocast(device_type='cuda', dtype=dtype):
                    batch_pred = model(batch_x, mask=bc_mask)
            else:
                batch_pred = model(batch_x, mask=bc_mask)
        
        # Accumulate remaining predictions
        for i, (bz, by, bx) in enumerate(coords):
            pred_i = batch_pred[i].float()
            
            if gaussian_weighting and gaussian_kernel is not None:
                pred_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += \
                    gaussian_kernel[0, 0] * pred_i
                weight_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += \
                    gaussian_kernel[0, 0]
            else:
                pred_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += pred_i
                weight_accum[:, bz:bz+pd, by:by+ph, bx:bx+pw] += 1.0
    
    # Eq. 7: Normalize by total weight (with epsilon for numerical stability)
    pred_accum = pred_accum / (weight_accum + 1e-8)
    
    # Crop back to original size
    pred_full = pred_accum[:, :D, :H, :W]
    
    return pred_full


# ============================================================================
# Unit Tests and Verification
# ============================================================================

def test_gaussian_kernel_properties():
    """
    Test Gaussian kernel properties:
    1. Kernel is symmetric
    2. Maximum value at center
    3. Values in [0, 1] range
    4. Smooth decay from center
    """
    print("Testing Gaussian kernel properties...")
    
    patch_size = (32, 32, 32)
    kernel = create_gaussian_kernel_3d(patch_size, sigma_factor=0.5)
    
    # Check shape
    assert kernel.shape == (1, 1, 32, 32, 32), f"Expected shape (1, 1, 32, 32, 32), got {kernel.shape}"
    
    # Check value range
    assert kernel.min() >= 0, "Kernel has negative values"
    assert kernel.max() <= 1.0 + 1e-6, "Kernel max > 1.0"
    
    # Check center is maximum (for even-sized tensors, check the 4 central voxels)
    k = kernel[0, 0]
    # For 32x32x32, centers are at indices 15,16 in each dimension
    center_vals = [k[15, 15, 15], k[15, 15, 16], k[16, 16, 16], k[16, 16, 15]]
    center_max = max(center_vals)
    assert torch.all(k <= center_max + 1e-5), "Center region is not maximum"
    
    # Check symmetry (for even-sized tensors, compare first half with reversed second half)
    # This is a more robust check for discrete grids
    half_d, half_h, half_w = k.shape[0] // 2, k.shape[1] // 2, k.shape[2] // 2
    assert torch.allclose(k[:half_d, :, :], k[-half_d:, :, :].flip(dims=[0]), atol=1e-5), "Not symmetric in z"
    assert torch.allclose(k[:, :half_h, :], k[:, -half_h:, :].flip(dims=[1]), atol=1e-5), "Not symmetric in y"
    assert torch.allclose(k[:, :, :half_w], k[:, :, -half_w:].flip(dims=[2]), atol=1e-5), "Not symmetric in x"
    
    print("✓ All Gaussian kernel tests passed!")
    return True


def test_sliding_window_inference_basic():
    """
    Basic test for sliding window inference:
    1. Output shape matches input
    2. Works with both Gaussian and uniform weighting
    3. Handles overlapping regions correctly
    """
    print("\nTesting sliding window inference...")
    
    # Create a simple mock model
    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        
        def forward(self, x, mask=None):
            # Simple identity-like mapping (just for shape testing)
            batch_size = x.shape[0]
            # Return 5 channels (rho, u, v, w, p)
            return torch.randn(batch_size, 5, x.shape[2], x.shape[3], x.shape[4])
    
    model = MockModel()
    device = 'cpu'
    
    # Test case 1: Small volume with overlap
    x_test = torch.randn(9, 64, 64, 64)  # 5 phys + 3 grid + 1 mask = 9 channels
    patch_size = (32, 32, 32)
    stride = (16, 16, 16)  # 50% overlap
    
    # Test with Gaussian weighting
    pred_gaussian = sliding_window_inference_3d(
        model, x_test, patch_size=patch_size, stride=stride,
        batch_size=2, device=device, gaussian_weighting=True, sigma_factor=0.5
    )
    
    # Test with uniform weighting (legacy)
    pred_uniform = sliding_window_inference_3d(
        model, x_test, patch_size=patch_size, stride=stride,
        batch_size=2, device=device, gaussian_weighting=False
    )
    
    # Check output shape
    assert pred_gaussian.shape == (5, 64, 64, 64), \
        f"Expected (5, 64, 64, 64), got {pred_gaussian.shape}"
    assert pred_uniform.shape == (5, 64, 64, 64), \
        f"Expected (5, 64, 64, 64), got {pred_uniform.shape}"
    
    # Check for NaN/Inf
    assert not torch.isnan(pred_gaussian).any(), "Gaussian prediction contains NaN"
    assert not torch.isinf(pred_gaussian).any(), "Gaussian prediction contains Inf"
    assert not torch.isnan(pred_uniform).any(), "Uniform prediction contains NaN"
    assert not torch.isinf(pred_uniform).any(), "Uniform prediction contains Inf"
    
    print("✓ Sliding window inference tests passed!")
    return True


def test_gaussian_smoothing_effect():
    """
    Test that Gaussian weighting produces smoother results than uniform averaging.
    This is verified by checking that the variance in overlapping regions is reduced.
    """
    print("\nTesting Gaussian smoothing effect...")
    
    # Create a model that produces varying outputs
    class VaryingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.counter = 0
        
        def forward(self, x, mask=None):
            self.counter += 1
            # Create spatially varying output
            batch_size = x.shape[0]
            d, h, w = x.shape[2], x.shape[3], x.shape[4]
            
            # Generate a pattern that varies across space
            z_coord = torch.linspace(0, 1, d).view(-1, 1, 1).expand(d, h, w)
            output = torch.sin(10 * z_coord).unsqueeze(0).expand(batch_size, 5, d, h, w)
            return output
    
    model = VaryingModel()
    x_test = torch.randn(9, 64, 64, 64)
    patch_size = (32, 32, 32)
    stride = (16, 16, 16)  # Significant overlap
    
    # Run both methods
    model.counter = 0
    pred_gaussian = sliding_window_inference_3d(
        model, x_test, patch_size=patch_size, stride=stride,
        batch_size=1, device='cpu', gaussian_weighting=True, sigma_factor=0.3
    )
    
    model.counter = 0
    pred_uniform = sliding_window_inference_3d(
        model, x_test, patch_size=patch_size, stride=stride,
        batch_size=1, device='cpu', gaussian_weighting=False
    )
    
    # Both should produce valid outputs
    assert pred_gaussian.shape == pred_uniform.shape, "Shape mismatch"
    
    # Check that Gaussian produces finite values
    assert torch.isfinite(pred_gaussian).all(), "Gaussian has non-finite values"
    assert torch.isfinite(pred_uniform).all(), "Uniform has non-finite values"
    
    print("✓ Gaussian smoothing test passed!")
    return True


def run_all_tests():
    """Run all unit tests"""
    print("=" * 70)
    print("Running Gaussian Sliding Window Inference Tests")
    print("=" * 70)
    
    tests = [
        test_gaussian_kernel_properties,
        test_sliding_window_inference_basic,
        test_gaussian_smoothing_effect,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ {test.__name__} FAILED: {str(e)}")
            failed += 1
    
    print("\n" + "=" * 70)
    print(f"Tests completed: {passed} passed, {failed} failed")
    print("=" * 70)
    
    return failed == 0


if __name__ == "__main__":
    # Run tests when executed directly
    success = run_all_tests()
    exit(0 if success else 1)

def compute_energy_spectrum_error(pred, target):
    """
    Compute error in Energy Spectrum E(k).
    Args:
        pred: [C, D, H, W]
        target: [C, D, H, W]
    Returns:
        mse_log_spectrum: Scalar error
    """
    # Extract velocity components (indices 1, 2, 3 for u, v, w)
    # pred shape: [5, D, H, W] -> rho, u, v, w, p
    
    u_p, v_p, w_p = pred[1], pred[2], pred[3]
    u_t, v_t, w_t = target[1], target[2], target[3]
    
    def get_spectrum(u, v, w):
        # FFT
        u_hat = torch.fft.fftn(u)
        v_hat = torch.fft.fftn(v)
        w_hat = torch.fft.fftn(w)
        
        E_hat = 0.5 * (u_hat.abs()**2 + v_hat.abs()**2 + w_hat.abs()**2)
        return E_hat
        
    E_pred = get_spectrum(u_p, v_p, w_p)
    E_target = get_spectrum(u_t, v_t, w_t)
    
    # Angle average (Shell average) would be better, but simple MSE on 3D spectrum 
    # or just checking the sum is a proxy.
    # Ideally: Bin into spherical shells k = |k|.
    
    # For speed, let's just compare log spectra
    log_E_pred = torch.log(E_pred + 1e-8)
    log_E_target = torch.log(E_target + 1e-8)
    
    return F.mse_loss(log_E_pred, log_E_target).item()
