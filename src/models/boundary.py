import torch
import torch.nn as nn
import torch.nn.functional as F

class HardBCEnforcer3D(nn.Module):
    """
    Enforces Hard Boundary Conditions (Dirichlet) on the output.
    Output = Model_Prediction * (1 - Mask) + BC_Value * Mask
    """
    def __init__(self, bc_value=0.0):
        super().__init__()
        self.bc_value = bc_value
        
    def forward(self, x, mask):
        """
        Args:
            x: [B, C, D, H, W] - Model output (physical variables)
            mask: [B, 1, D, H, W] - Boundary mask (1=boundary, 0=fluid)
        """
        if mask is None:
            return x
            
        # Ensure mask shape matches x
        if mask.shape[-3:] != x.shape[-3:]:
            mask = F.interpolate(mask, size=x.shape[-3:], mode='nearest')
            
        return x * (1.0 - mask) + self.bc_value * mask

class HelmholtzHead3D(nn.Module):
    """
    Helmholtz Decomposition Head for Compressible Flow.
    Predicts Vector Potential Psi (Solenoidal) AND Scalar Potential Phi (Irrotational).
    
    u = curl(Psi) + grad(Phi)
    
    - Psi handles vorticity (div u_sol = 0).
    - Phi handles compressibility (curl u_irr = 0).
    
    This resolves the "Divergence Paradox" for M=1.0 flows.
    """
    def __init__(self, in_chans):
        super().__init__()
        # Psi (3 components) + Phi (1 component)
        self.conv_psi = nn.Conv3d(in_chans, 3, kernel_size=3, padding=1)
        self.conv_phi = nn.Conv3d(in_chans, 1, kernel_size=3, padding=1)
        
    def forward(self, x, mask=None):
        # x: [B, C, D, H, W]
        
        # 1. Vector Potential (Solenoidal)
        psi = self.conv_psi(x) # [B, 3, D, H, W]
        
        # 2. Scalar Potential (Irrotational)
        phi = self.conv_phi(x) # [B, 1, D, H, W]
        
        # 数值稳定性：对 Potential 进行裁剪
        psi = torch.clamp(psi, min=-2.0, max=2.0)
        phi = torch.clamp(phi, min=-2.0, max=2.0)
        
        # Soft Masking on Potentials (Optional, for BC stability)
        if mask is not None:
            if mask.shape[-3:] != psi.shape[-3:]:
                mask = F.interpolate(mask, size=psi.shape[-3:], mode='nearest')
            # Masking Psi ensures u_sol is tangential at boundary
            psi = psi * (1.0 - mask)
            # Masking Phi ensures u_irr is 0 at boundary (No-slip/No-penetration contribution)
            phi = phi * (1.0 - mask)

        # 3. Compute Curl(Psi)
        psi_x = psi[:, 0:1]
        psi_y = psi[:, 1:2]
        psi_z = psi[:, 2:3]
        
        def grad_x(f):
            # [B, 1, D, H, W]
            # Central difference with replication padding (Neumann BC approximation)
            f_pad = F.pad(f, (1, 1, 0, 0, 0, 0), mode='replicate')
            return (f_pad[:, :, :, :, 2:] - f_pad[:, :, :, :, :-2]) / 2.0
            
        def grad_y(f):
            f_pad = F.pad(f, (0, 0, 1, 1, 0, 0), mode='replicate')
            return (f_pad[:, :, :, 2:, :] - f_pad[:, :, :, :-2, :]) / 2.0
            
        def grad_z(f):
            f_pad = F.pad(f, (0, 0, 0, 0, 1, 1), mode='replicate')
            return (f_pad[:, :, 2:, :, :] - f_pad[:, :, :-2, :, :]) / 2.0
            
        u_sol = grad_y(psi_z) - grad_z(psi_y)
        v_sol = grad_z(psi_x) - grad_x(psi_z)
        w_sol = grad_x(psi_y) - grad_y(psi_x)
        
        # 4. Compute Grad(Phi)
        u_irr = grad_x(phi)
        v_irr = grad_y(phi)
        w_irr = grad_z(phi)
        
        # 5. Combine: u = u_sol + u_irr
        u = u_sol + u_irr
        v = v_sol + v_irr
        w = w_sol + w_irr
        
        vel = torch.cat([u, v, w], dim=1)
        
        # Return velocity and potentials (for analysis/loss if needed)
        return vel, psi, phi

# Alias for backward compatibility (temporarily) or replacement
VectorPotentialHead3D = HelmholtzHead3D
