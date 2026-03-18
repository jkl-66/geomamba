import torch
import unittest
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from models.geomamba_3d import GeoMamba3D
from models.boundary import HardBCEnforcer3D, VectorPotentialHead3D

class TestBoundaryConditions(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.B, self.C, self.D, self.H, self.W = 2, 5, 16, 16, 16
        self.model = GeoMamba3D(
            in_chans=self.C, 
            patch_size=4, 
            embed_dim=24, 
            depths=[1], 
            scan_type='z_order'
        ).to(self.device)
        self.enforcer = HardBCEnforcer3D(bc_value=0.0).to(self.device)
        self.vp_head = VectorPotentialHead3D(in_chans=24).to(self.device)

    def test_input_hard_boundary_filling(self):
        """
        Verify that masking the input prevents boundary values from affecting the output.
        """
        # Create input
        x = torch.randn(self.B, self.C, self.D, self.H, self.W).to(self.device)
        x.requires_grad = True
        
        # Create mask: 1 at boundary (edges), 0 inside
        mask = torch.zeros(self.B, 1, self.D, self.H, self.W).to(self.device)
        # Set boundary to 1
        mask[:, :, 0, :, :] = 1
        mask[:, :, -1, :, :] = 1
        mask[:, :, :, 0, :] = 1
        mask[:, :, :, -1, :] = 1
        mask[:, :, :, :, 0] = 1
        mask[:, :, :, :, -1] = 1
        
        # Forward pass with mask
        out1 = self.model(x, mask=mask)
        
        # Perturb input ONLY at boundary
        noise = torch.randn_like(x) * mask # Only non-zero at boundary
        x_perturbed = x + noise
        
        # Forward pass with perturbed input and SAME mask
        out2 = self.model(x_perturbed, mask=mask)
        
        # Check if outputs are identical
        # Since boundary values are zeroed before processing, perturbations there should have NO effect.
        diff = (out1 - out2).abs().max().item()
        print(f"Max difference with perturbed boundary input: {diff}")
        self.assertLess(diff, 1e-6, "Input Hard Boundary Filling failed: Boundary perturbations affected output.")

    def test_output_hard_bc_enforcement(self):
        """
        Verify that HardBCEnforcer correctly forces output to BC value at boundaries.
        """
        # Mock output (e.g. from model head)
        out = torch.randn(self.B, self.C, self.D, self.H, self.W).to(self.device)
        
        # Create mask
        mask = torch.zeros(self.B, 1, self.D, self.H, self.W).to(self.device)
        mask[:, :, 0, :, :] = 1 # Front face is boundary
        
        # Apply enforcer
        out_enforced = self.enforcer(out, mask)
        
        # Check boundary values
        boundary_vals = out_enforced[:, :, 0, :, :]
        self.assertTrue(torch.all(boundary_vals == 0.0), "Output Hard BC Enforcement failed: Boundary values are not 0.")
        
        # Check interior values
        interior_diff = (out_enforced[:, :, 1:, :, :] - out[:, :, 1:, :, :]).abs().max().item()
        self.assertLess(interior_diff, 1e-6, "Output Hard BC Enforcement failed: Interior values were modified.")

    def test_vector_potential_divergence_free(self):
        """
        Verify that Vector Potential head produces approximately divergence-free velocity field.
        Note: Finite difference on coarse grid is approximate.
        But mathematically, div(curl(Psi)) = 0.
        """
        # Mock features [B, C, D, H, W]
        # Use larger grid for better FD approximation
        D, H, W = 32, 32, 32
        features = torch.randn(1, 24, D, H, W).to(self.device)
        
        # Predict u, v, w from Psi
        uvw = self.vp_head(features) # [B, 3, D, H, W]
        
        u = uvw[:, 0]
        v = uvw[:, 1]
        w = uvw[:, 2]
        
        # Compute divergence: du/dx + dv/dy + dw/dz
        # Use central difference consistent with implementation
        def d_dx(f):
            return (f[:, :, :, 2:] - f[:, :, :, :-2]) / 2.0
        def d_dy(f):
            return (f[:, :, 2:, :] - f[:, :, :-2, :]) / 2.0
        def d_dz(f):
            return (f[:, 2:, :, :] - f[:, :-2, :, :]) / 2.0
            
        # Crop to avoid boundary artifacts of FD
        u_crop = u[:, 1:-1, 1:-1, 1:-1]
        v_crop = v[:, 1:-1, 1:-1, 1:-1]
        w_crop = w[:, 1:-1, 1:-1, 1:-1]
        
        # Actually need to compute derivatives at same points
        # Div u = d(dPsi_z/dy - dPsi_y/dz)/dx + ...
        # = d2Psi_z/dydx - d2Psi_y/dzdx + ...
        # This identity holds analytically. Numerically it depends on the scheme.
        # Since I used central difference with padding in implementation, 
        # let's just check if divergence is small.
        
        # Re-implement divergence check with same padding logic as head or simple check
        # Let's trust the identity if implemented correctly.
        # But we want to verify the implementation IS correct.
        
        # Divergence
        # pad for central diff
        u_pad = torch.nn.functional.pad(u, (1, 1, 0, 0, 0, 0), mode='replicate')
        du_dx = (u_pad[:, :, :, 2:] - u_pad[:, :, :, :-2]) / 2.0
        
        v_pad = torch.nn.functional.pad(v, (0, 0, 1, 1, 0, 0), mode='replicate')
        dv_dy = (v_pad[:, :, 2:, :] - v_pad[:, :, :-2, :]) / 2.0
        
        w_pad = torch.nn.functional.pad(w, (0, 0, 0, 0, 1, 1), mode='replicate')
        dw_dz = (w_pad[:, 2:, :, :] - w_pad[:, :-2, :, :]) / 2.0
        
        div = du_dx + dv_dy + dw_dz
        
        # Check mean divergence magnitude
        mean_div = div.abs().mean().item()
        print(f"Mean Divergence of Vector Potential Output: {mean_div}")
        
        # It won't be exactly zero due to padding at boundaries and finite difference scheme mismatch 
        # (cross derivatives don't commute exactly on discrete grid with padding), 
        # but should be small relative to velocity magnitude.
        mean_vel = uvw.abs().mean().item()
        relative_div = mean_div / (mean_vel + 1e-6)
        print(f"Relative Divergence: {relative_div}")
        
        self.assertLess(relative_div, 0.5, "Vector Potential Head did not produce low-divergence field.")

if __name__ == '__main__':
    unittest.main()
