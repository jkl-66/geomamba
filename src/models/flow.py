import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat, einsum
import numpy as np

class FlowMatchingDecoder(nn.Module):
    """
    流匹配解码器：根据 GeoMamba 提取的上下文条件预测向量场 v_t。
    """
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        # 封装 MLP 网络
        self.net = nn.Sequential(
            nn.Linear(input_dim + output_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x_t, t, condition):
        """
        Args:
            x_t: [B, L, out_dim] - 当前加噪状态
            t: [B, 1] - 时间步
            condition: [B, L, d_model] - 几何上下文条件
        """
        # 使用 einops 优雅地扩展时间步维度
        if t.dim() == 2:
            t_emb = repeat(t, 'b 1 -> b l 1', l=x_t.shape[1])
        else:
            t_emb = t
            
        # 特征拼接与预测
        inp = torch.cat([x_t, t_emb, condition], dim=-1)
        return self.net(inp)

class SpectralLoss3D(nn.Module):
    """
    3D Spectral Loss using FFT
    Target: Force model to learn high-frequency turbulence details.
    Loss = || W * (FFT3d(Pred) - FFT3d(GT)) ||^2
    W(k) = k^alpha (Weighted Spectral Loss)
    """
    def __init__(self, lambda_spec=0.1, alpha=1.0):
        super().__init__()
        self.lambda_spec = lambda_spec
        self.alpha = alpha
        self.k_grid = None

    def forward(self, pred, target):
        """
        Args:
            pred, target: [B, C, D, H, W] or [B, D, H, W, C]
        """
        # Ensure [B, C, D, H, W]
        if pred.shape[-1] < 10 and pred.dim() == 5: # likely [B, D, H, W, C]
            pred = pred.permute(0, 4, 1, 2, 3).contiguous()
            target = target.permute(0, 4, 1, 2, 3).contiguous()
            
        B, C, D, H, W = pred.shape
        device = pred.device
            
        # FFT over spatial dims (D, H, W) -> (-3, -2, -1)
        # Use rfftn for real inputs to improve stability and performance
        fft_pred = torch.fft.rfftn(pred, dim=(-3, -2, -1), norm='ortho')
        fft_target = torch.fft.rfftn(target, dim=(-3, -2, -1), norm='ortho')
        
        # Compute Wave number grid k if not cached or shape changed
        if self.k_grid is None or self.k_grid.shape != (D, H, W):
            kx = torch.fft.fftfreq(W, d=1.0, device=device)
            ky = torch.fft.fftfreq(H, d=1.0, device=device)
            # For rfftn, the last dimension is truncated to W//2 + 1
            # We need to handle this grid mismatch if we want exact k-weighting.
            # However, for stability, we can just compute k for the full grid and slice, 
            # OR just use full fftn if rfftn is too complex to adapt the k-grid for.
            # Let's try to stick to rfftn but adapt k-grid.
            
            kz = torch.fft.fftfreq(D, d=1.0, device=device)
            
            # rfftn last dim frequencies are non-negative
            kx_r = torch.fft.rfftfreq(W, d=1.0, device=device)
            
            # Note: rfftn computes FFT over last dim as Real->Complex.
            # dim order in meshgrid: indexing='ij' -> (D, H, W_r)
            
            Kz, Ky, Kx = torch.meshgrid(kz, ky, kx_r, indexing='ij')
            self.k_grid = torch.sqrt(Kx**2 + Ky**2 + Kz**2)
            self.k_grid[0, 0, 0] = 0.0 
            
        # Weighting: W = k^alpha
        # Normalize weight to avoid exploding loss
        weight = (self.k_grid ** self.alpha).unsqueeze(0).unsqueeze(0) # [1, 1, D, H, W_r]
        weight = weight / (weight.mean() + 1e-6)
        
        # Complex difference L2 norm with weighting
        diff = fft_pred - fft_target
        weighted_diff = diff * weight
        
        loss = torch.view_as_real(weighted_diff).pow(2).mean()
        
        return self.lambda_spec * loss


class SpectralTKELoss(nn.Module):
    """
    频域动能整形损失（Spectral TKE Shaping Loss）。

    物理动机：
    - 对抗 MSE 的条件均值回归（低频坍缩）：对含能区施加高权重锚定大涡旋能量。
    - 抑制 Mamba Z-Order/Hilbert 扫描引入的高频伪影：对耗散区施加拟涡能惩罚（∝ k^2）。

    损失计算流程：
        1. 提取速度场 [u, v, w]（通道索引 1, 2, 3）
        2. 3D rfftn（FP32，避免 CUFFT BF16 错误）
        3. 计算动能谱密度 E = 0.5 * (|û|² + |v̂|² + |ŵ|²)
        4. 按波数分段施加权重 W_k：
           - k ≤ k_low  : W = w_low   （含能区，强制大涡旋学习）
           - k_low < k ≤ k_high: W = 1.0 （惯性子区，自由演化）
           - k > k_high : W = alpha * k² （耗散区，拟涡能惩罚）
        5. 加权对数 MSE: mean(W_k * |log(E_pred+ε) - log(E_gt+ε)|²)

    Args:
        lambda_spec : 损失系数（建议初始值 0.5~1.0）
        k_low       : 含能区上界波数（对应 64^3 场约为 30）
        k_high      : 惯性子区上界波数（对应 64^3 场约为 100）
        w_low       : 含能区权重（默认 10.0）
        alpha       : 耗散区拟涡能惩罚系数（默认 0.01）
        eps         : 对数计算数值保护（默认 1e-10）
    """
    def __init__(self, lambda_spec=1.0, k_low=30.0, k_high=100.0,
                 w_low=10.0, alpha=0.01, eps=1e-10):
        super().__init__()
        self.lambda_spec = lambda_spec
        self.k_low  = k_low
        self.k_high = k_high
        self.w_low  = w_low
        self.alpha  = alpha
        self.eps    = eps

        # 缓存波数网格与权重张量（按空间尺寸 key）
        self._k_cache = {}   # key: (D, H, W) -> k_mag tensor
        self._w_cache = {}   # key: (D, H, W) -> W_k tensor (与 rfftn 输出形状一致)

    def _get_k_grid(self, D, H, W, device):
        key = (D, H, W)
        if key not in self._k_cache or self._k_cache[key].device != device:
            # rfftn 最后一维输出为 W//2 + 1
            kz = torch.fft.fftfreq(D, d=1.0 / D, device=device)   # 物理波数 k = n（为简洁）
            ky = torch.fft.fftfreq(H, d=1.0 / H, device=device)
            kx = torch.fft.rfftfreq(W, d=1.0 / W, device=device)  # rfftfreq for real FFT
            # 使用 2π 标准化波数（k_phys = 2π * f，此处简化为格点波数 n 进行分区）
            Kz, Ky, Kx = torch.meshgrid(kz, ky, kx, indexing='ij')
            k_mag = torch.sqrt(Kx**2 + Ky**2 + Kz**2)
            k_mag[0, 0, 0] = 0.0  # DC 分量置 0
            self._k_cache[key] = k_mag
        return self._k_cache[key]

    def _get_weight(self, k_mag, device):
        key = tuple(k_mag.shape)
        if key not in self._w_cache or self._w_cache[key].device != device:
            W_k = torch.ones_like(k_mag)
            # 含能区：低波数锚定
            W_k = torch.where(k_mag <= self.k_low,
                              torch.full_like(W_k, self.w_low), W_k)
            # 惯性子区：保持 1.0（已初始化为 1.0，无需操作）
            # 耗散区：拟涡能惩罚 W = alpha * k^2
            W_k = torch.where(k_mag > self.k_high,
                              self.alpha * k_mag**2, W_k)
            self._w_cache[key] = W_k
        return self._w_cache[key]

    def forward(self, pred, target):
        """
        Args:
            pred, target : [B, C, D, H, W]，C 的通道顺序为 (rho, u, v, w, p)
        Returns:
            损失标量（FP32）
        """
        # --- 强制 FP32，避免 BF16/FP16 下 CUFFT 溢出 ---
        pred   = pred.float()
        target = target.float()

        B, C, D, H, W = pred.shape

        # --- 通道数不足时跳过（安全保护）---
        if C < 4:
            return torch.tensor(0.0, device=pred.device)

        # --- 提取速度场 (通道 1:4 为 u, v, w)
        # 关键修复：使用 .contiguous() 确保内存连续性
        # pred[:, 1] 返回非连续张量（stride != 1），cuFFT 对非连续内存有已知 CUFFT_INTERNAL_ERROR
        u_p = pred[:, 1].contiguous()
        v_p = pred[:, 2].contiguous()
        w_p = pred[:, 3].contiguous()
        u_t = target[:, 1].contiguous()
        v_t = target[:, 2].contiguous()
        w_t = target[:, 3].contiguous()

        # --- 奇数尺寸 padding 保护 ---
        # cuFFT 对某些奇数尺寸在特定 CUDA 版本下有已知 bug，padding 到偶数规避
        pad_d = (D % 2 != 0)
        pad_h = (H % 2 != 0)
        pad_w = (W % 2 != 0)
        if pad_d or pad_h or pad_w:
            pad = (0, int(pad_w), 0, int(pad_h), 0, int(pad_d))
            u_p = F.pad(u_p, pad)
            v_p = F.pad(v_p, pad)
            w_p = F.pad(w_p, pad)
            u_t = F.pad(u_t, pad)
            v_t = F.pad(v_t, pad)
            w_t = F.pad(w_t, pad)
            D_f, H_f, W_f = u_p.shape[-3], u_p.shape[-2], u_p.shape[-1]
        else:
            D_f, H_f, W_f = D, H, W

        # --- 3D rfftn (norm="forward" 与任务书规范一致) ---
        def tke_density(u, v, w):
            """计算 TKE 谱密度，所有操作在 FP32 连续内存上执行。"""
            try:
                u_hat = torch.fft.rfftn(u, dim=(-3, -2, -1), norm='forward')
                v_hat = torch.fft.rfftn(v, dim=(-3, -2, -1), norm='forward')
                w_hat = torch.fft.rfftn(w, dim=(-3, -2, -1), norm='forward')
            except RuntimeError:
                # cuFFT 内部错误兜底：降级到 CPU 计算后移回 GPU
                dev = u.device
                u_hat = torch.fft.rfftn(u.cpu(), dim=(-3, -2, -1), norm='forward').to(dev)
                v_hat = torch.fft.rfftn(v.cpu(), dim=(-3, -2, -1), norm='forward').to(dev)
                w_hat = torch.fft.rfftn(w.cpu(), dim=(-3, -2, -1), norm='forward').to(dev)
            return 0.5 * (u_hat.abs()**2 + v_hat.abs()**2 + w_hat.abs()**2)

        E_pred   = tke_density(u_p, v_p, w_p)  # [B, D_f, H_f, W_f//2+1]
        E_target = tke_density(u_t, v_t, w_t)

        # --- 波数网格与分段权重（按实际 FFT 输入尺寸缓存）---
        k_mag = self._get_k_grid(D_f, H_f, W_f, pred.device)   # [D_f, H_f, W_f//2+1]
        W_k   = self._get_weight(k_mag, pred.device)             # [D_f, H_f, W_f//2+1]

        # [B, D_f, H_f, W_f//2+1] 与 [D_f, H_f, W_f//2+1] 广播
        log_diff_sq = (torch.log(E_pred + self.eps) - torch.log(E_target + self.eps))**2
        loss = (W_k.unsqueeze(0) * log_diff_sq).mean()

        return self.lambda_spec * loss


class PhysicsLoss(nn.Module):

    """
    Physics-Informed Loss (PDE Residuals & Spectral)
    Supports both Grid-based (Finite Difference) and Point-based (k-NN) calculation.
    """
    def __init__(self, lambda_phy=0.1, k_neighbors=8, stats=None, grid_step=1.0/64, dt=1.0, padding_mode='replicate',
                 w_cont=1.0, w_mom=1.0, w_pres=0.0):
        super().__init__()
        self.lambda_phy = lambda_phy
        self.k = k_neighbors
        self.stats = stats
        self.grid_step = grid_step # dx = dy = dz
        self.dt = dt # Time step for unsteady residuals
        self.padding_mode = padding_mode
        self.w_cont = w_cont
        self.w_mom = w_mom
        self.w_pres = w_pres
        self._knn_cache = {}
        
        # Finite Difference Kernels (Central Difference)
        # d/dx: [-0.5, 0, 0.5]
        self.register_buffer('kernel_diff', torch.tensor([[[[-0.5, 0, 0.5]]]], dtype=torch.float32))

    def _compute_grid_gradients(self, field):
        """
        Compute gradients on grid using central difference with padding.
        field: [B, 1, D, H, W]
        """
        # Pad for boundary
        # Force circular padding for periodic boundary conditions
        field_pad = F.pad(field, (1, 1, 1, 1, 1, 1), mode='circular')
        
        # Gradient kernels
        k = self.kernel_diff.to(field.device) # [1, 1, 1, 3] for 1D conv
        
        # dx: convolve on W dim
        # Conv3d weight: [Out, In, D, H, W]
        k_x = k.view(1, 1, 1, 1, 3)
        dx = F.conv3d(field_pad, k_x, padding=0)[:, :, 1:-1, 1:-1, :]
        
        # dy: convolve on H dim
        k_y = k.view(1, 1, 1, 3, 1)
        dy = F.conv3d(field_pad, k_y, padding=0)[:, :, 1:-1, :, 1:-1]
        
        # dz: convolve on D dim
        k_z = k.view(1, 1, 3, 1, 1)
        dz = F.conv3d(field_pad, k_z, padding=0)[:, :, :, 1:-1, 1:-1]
        
        return dx / self.grid_step, dy / self.grid_step, dz / self.grid_step

    def forward_grid(self, pred_v, prev_v=None, mask=None, target_v=None, w_grad=0.0):
        """
        Compute Unsteady Navier-Stokes residuals on structured grid.
        pred_v: [B, C, D, H, W] - Current Step (t+dt)
        prev_v: [B, C, D, H, W] - Previous Step (t)
        mask: [B, 1, D, H, W] - Boundary Mask (1 for Wall/Boundary, 0 for Inner)
        target_v: [B, C, D, H, W] - Ground Truth (for Gradient Loss)
        w_grad: Weight for Gradient Loss
        """
        # Identify channels
        C = pred_v.shape[1]
        if C == 5:
            rho, u, v, w, p = pred_v[:, 0:1], pred_v[:, 1:2], pred_v[:, 2:3], pred_v[:, 3:4], pred_v[:, 4:5]
            has_w = True
            # Clamp rho to avoid division by zero
            rho = torch.clamp(rho, min=1e-4)
        elif C == 4: # rho, u, v, p (2D/pseudo-3D) or u,v,w,p?
            # Assume u, v, w, p if 3D context
            u, v, w, p = pred_v[:, 0:1], pred_v[:, 1:2], pred_v[:, 2:3], pred_v[:, 3:4]
            rho = torch.ones_like(p) # Incompressible assumption if rho missing
            has_w = True
        else:
            return torch.tensor(0.0, device=pred_v.device)

        # Gradient Loss (Curriculum Phase 3)
        gradient_loss = 0.0
        if w_grad > 0.0 and target_v is not None:
            # Calculate gradients for Pred and GT
            # Target channels: rho(0), p(4)
            
            # Pred Gradients
            drho_dx, drho_dy, drho_dz = self._compute_grid_gradients(rho)
            dp_dx, dp_dy, dp_dz = self._compute_grid_gradients(p)
            
            # GT Gradients
            rho_gt = target_v[:, 0:1]
            p_gt = target_v[:, 4:5]
            
            drho_gt_dx, drho_gt_dy, drho_gt_dz = self._compute_grid_gradients(rho_gt)
            dp_gt_dx, dp_gt_dy, dp_gt_dz = self._compute_grid_gradients(p_gt)
            
            # Loss = L1(Grad_Pred, Grad_GT) for sparsity (TV-like)
            grad_rho_loss = torch.abs(drho_dx - drho_gt_dx) + torch.abs(drho_dy - drho_gt_dy) + torch.abs(drho_dz - drho_gt_dz)
            grad_p_loss = torch.abs(dp_dx - dp_gt_dx) + torch.abs(dp_dy - dp_gt_dy) + torch.abs(dp_dz - dp_gt_dz)
            
            # Apply Mask to Gradient Loss
            if mask is not None:
                weight = 1.0 - mask
                gradient_loss = ((grad_rho_loss + grad_p_loss) * weight).sum() / (weight.sum() + 1e-6)
            else:
                gradient_loss = (grad_rho_loss + grad_p_loss).mean()

        # Time Derivatives (Backward Difference)
        # dt is assumed to be self.dt
        dt = self.dt
        
        if prev_v is not None:
             # Identify channels for prev_v
            if prev_v.shape[1] == 5:
                rho_prev, u_prev, v_prev, w_prev, p_prev = prev_v[:, 0:1], prev_v[:, 1:2], prev_v[:, 2:3], prev_v[:, 3:4], prev_v[:, 4:5]
            elif prev_v.shape[1] == 4:
                u_prev, v_prev, w_prev, p_prev = prev_v[:, 0:1], prev_v[:, 1:2], prev_v[:, 2:3], prev_v[:, 3:4]
                rho_prev = torch.ones_like(p_prev)
            
            d_rho_dt = (rho - rho_prev) / dt
            d_u_dt = (u - u_prev) / dt
            d_v_dt = (v - v_prev) / dt
            d_w_dt = (w - w_prev) / dt
        else:
            # Fallback to steady state assumption (or 0)
            d_rho_dt = torch.zeros_like(rho)
            d_u_dt = torch.zeros_like(u)
            d_v_dt = torch.zeros_like(v)
            d_w_dt = torch.zeros_like(w)

        # 1. Continuity Eq:
        # Compressible: d_rho/dt + div(rho * u) = 0
        
        # Calculate Mass Flux
        rho_u = rho * u
        rho_v = rho * v
        rho_w = rho * w
        
        d_rho_u_dx, _, _ = self._compute_grid_gradients(rho_u)
        _, d_rho_v_dy, _ = self._compute_grid_gradients(rho_v)
        _, _, d_rho_w_dz = self._compute_grid_gradients(rho_w)
        
        div_rho_u = d_rho_u_dx + d_rho_v_dy + d_rho_w_dz
        continuity_sq = (d_rho_dt + div_rho_u) ** 2
        
        # 2. Momentum Eq: d_u/dt + (u.grad)u + grad(p)/rho - nu*laplacian(u) = 0
        # Neglecting viscosity (nu=0) for Euler check, or high Re.
        
        dp_dx, dp_dy, dp_dz = self._compute_grid_gradients(p)
        
        du_dx, du_dy, du_dz = self._compute_grid_gradients(u)
        dv_dx, dv_dy, dv_dz = self._compute_grid_gradients(v)
        dw_dx, dw_dy, dw_dz = self._compute_grid_gradients(w)
        
        # Convection x-component
        conv_u = u * du_dx + v * du_dy + w * du_dz
        res_u = d_u_dt + conv_u + dp_dx / (rho + 1e-4)
        
        # Convection y-component
        conv_v = u * dv_dx + v * dv_dy + w * dv_dz
        res_v = d_v_dt + conv_v + dp_dy / (rho + 1e-4)
        
        # Convection z-component
        conv_w = u * dw_dx + v * dw_dy + w * dw_dz
        res_w = d_w_dt + conv_w + dp_dz / (rho + 1e-4)
        
        # 裁剪残差范围，防止数值爆炸
        res_u = torch.clamp(res_u, min=-10.0, max=10.0)
        res_v = torch.clamp(res_v, min=-10.0, max=10.0)
        res_w = torch.clamp(res_w, min=-10.0, max=10.0)
        
        momentum_sq = res_u**2 + res_v**2 + res_w**2
        
        # 3. Apply Mask (Ignore Boundary)
        if mask is not None:
            # mask is 1 for boundary, 0 for inner
            # we want to keep inner, so weight = 1 - mask
            # Ensure mask is broadcastable or same shape
            weight = 1.0 - mask
            
            # Apply weight
            continuity_loss = (continuity_sq * weight).sum() / (weight.sum() + 1e-6)
            momentum_loss = (momentum_sq * weight).sum() / (weight.sum() + 1e-6)
        else:
            continuity_loss = continuity_sq.mean()
            momentum_loss = momentum_sq.mean()
        
        # 4. Pressure Regularization (Optional)
        pressure_loss = 0.0
        
        return self.w_cont * continuity_loss + self.w_mom * momentum_loss + self.w_pres * pressure_loss + w_grad * gradient_loss

    def forward(self, pred_v, coords=None, target_v=None, mask=None, w_grad=0.0):
        """
        Args:
            pred_v: [B, N, C] (Point) or [B, C, D, H, W] (Grid) or [B, D, H, W, C]
            coords: [B, N, 3] - Optional for Grid (used as prev_v/target_v in some contexts?)
                    Wait, looking at call site: criterion_phy(preds, prev_state, mask=bc_mask)
                    So coords maps to prev_state.
            target_v: Optional Ground Truth for relative pressure loss
            mask: [B, 1, D, H, W] - Boundary Mask
            w_grad: Gradient Loss weight
        """
        # Check input format
        if pred_v.dim() == 5:
            # Grid mode
            if pred_v.shape[-1] < 10: # [B, D, H, W, C] -> Permute
                 pred_v = pred_v.permute(0, 4, 1, 2, 3)
            
            # Handle prev_v/target_v logic.
            # In train_3d.py: criterion_phy(preds, prev_state, mask=bc_mask)
            # So coords arg receives prev_state.
            prev_v = coords 
            
            if prev_v is not None and prev_v.dim() == 5 and prev_v.shape[-1] < 10:
                 prev_v = prev_v.permute(0, 4, 1, 2, 3)
            
            if target_v is not None and target_v.dim() == 5 and target_v.shape[-1] < 10:
                 target_v = target_v.permute(0, 4, 1, 2, 3)
                 
            return self.lambda_phy * self.forward_grid(pred_v, prev_v, mask=mask, target_v=target_v, w_grad=w_grad)
            
        # Point mode (Fall back to k-NN)
        # ... (Keep existing logic)
        B, N, C = pred_v.shape
        if coords is None or N < self.k + 1: 
            return torch.tensor(0.0, device=pred_v.device, requires_grad=True)
        
        # 1. 高效分块计算 k-NN 以节省内存
        idx = self._get_knn_indices(coords)
        
        # 构建批次索引
        batch_indices = torch.arange(B, device=coords.device)[:, None, None]
        neighbor_coords = rearrange(coords[batch_indices, idx], 'b n k c -> b n k c')
        neighbor_v = rearrange(pred_v[batch_indices, idx], 'b n k c -> b n k c')
        
        # 2. 计算局部差异
        coords_rep = repeat(coords, 'b n c -> b n k c', k=self.k)
        pred_v_rep = repeat(pred_v, 'b n c -> b n k c', k=self.k)
        
        dx = neighbor_coords - coords_rep # [B, N, k, 3]
        dv = neighbor_v - pred_v_rep      # [B, N, k, C]
        
        # 3. 权重计算 (反距离平方权重)
        dist_sq = (dx ** 2).sum(dim=-1, keepdim=True) + 1e-8
        # 对于 [0, 1] 坐标，dx 可能非常小，导致 weights 非常大
        # 这会导致 loss 值剧烈增加，但这反映了真实的物理梯度量级
        weights = 1.0 / dist_sq
        
        # A. 平滑项 (Dirichlet Energy)
        smoothness_loss = (dv ** 2 * weights).mean()
        
        # 物理约束损失 (Navier-Stokes)
        # 支持 2D (u,v) 或 3D (u,v,w)
        if C >= 4: # 假设至少有 rho, u, v, p. 如果是 3D，可能有 w
            has_w = C >= 5 # rho, u, v, w, p
            
            # 1. 连续性方程 (Divergence-free condition for incompressible flow)
            # div(u) = du/dx + dv/dy (+ dw/dz)
            
            # 物理量反归一化 (如果提供了统计信息)
            if self.stats is not None:
                # 获取统计参数
                std_u = torch.tensor(self.stats['Vx']['std'], device=pred_v.device)
                mean_u = torch.tensor(self.stats['Vx']['mean'], device=pred_v.device)
                std_v = torch.tensor(self.stats['Vy']['std'], device=pred_v.device)
                mean_v = torch.tensor(self.stats['Vy']['mean'], device=pred_v.device)
                
                u_norm = pred_v[..., 1]
                v_norm = pred_v[..., 2]
                u = u_norm * std_u + mean_u
                v = v_norm * std_v + mean_v
                
                if has_w:
                    std_w = torch.tensor(self.stats.get('Vz', self.stats['Vx'])['std'], device=pred_v.device)
                    mean_w = torch.tensor(self.stats.get('Vz', self.stats['Vx'])['mean'], device=pred_v.device)
                    w_norm = pred_v[..., 3]
                    w = w_norm * std_w + mean_w
                    velocity = torch.stack([u, v, w], dim=-1) # [B, N, 3]
                else:
                    velocity = torch.stack([u, v], dim=-1) # [B, N, 2]
            else:
                if has_w:
                    velocity = pred_v[..., 1:4] # [B, N, 3]
                else:
                    velocity = pred_v[..., 1:3] # [B, N, 2]

            # 邻域速度差异
            neighbor_velocity = repeat(velocity, 'b n c -> b n k c', k=self.k) # 简化：假设 neighbor_v 已经包含正确的值，这里为了简单直接用 pred_v 的邻域近似
            # 正确做法是取 neighbor_v 的对应通道并反归一化，类似于上面。
            # 为了代码简洁，我们直接计算 dv (已经在上面计算了) 的相关部分
            
            # dv: [B, N, k, C]
            # 我们需要 velocity components 的 dv
            if has_w:
                dv_vel = dv[..., 1:4] # u, v, w
                dim_vel = 3
            else:
                dv_vel = dv[..., 1:3] # u, v
                dim_vel = 2
            
            dx_vel = dx[..., 0:dim_vel] # [B, N, K, 2 or 3]
            
            # 局部导数近似: [B, N, dim, dim]
            # grad_vel[b, n, i, j] = ∂u_i / ∂x_j
            grad_vel = einsum(dv_vel * weights, dx_vel, 'b n k i, b n k j -> b n i j') * (self.k ** 0.5)
            
            # div(u) = trace(grad_u)
            div_u = torch.diagonal(grad_vel, dim1=-2, dim2=-1).sum(-1)
            continuity_loss = (div_u ** 2).mean()
            
            # 2. 动量方程对流项 (Convection term: (u·∇)u)
            # conv_u_i = Σ_j u_j * ∂u_i/∂x_j
            convection = einsum(velocity, grad_vel, 'b n j, b n i j -> b n i')
            momentum_loss = (convection ** 2).mean()
            
            phy_total = smoothness_loss + 0.01 * continuity_loss
        else:
            phy_total = smoothness_loss

        # 移除 torch.cuda.empty_cache() 以提升训练速度
        return self.lambda_phy * phy_total

    def _get_knn_indices(self, coords, chunk_size=4096):
        """
        Computes k-NN indices using batched operations on GPU.
        Optimized for memory efficiency with chunking.
        """
        B, N, _ = coords.shape
        device = coords.device
        
        # 1. Check Static Grid Cache (Optimization for fixed mesh)
        is_static = False
        if B > 1:
            # Check if first two samples are identical
            is_static = torch.allclose(coords[0, :100], coords[1, :100], atol=1e-6)
        
        cache_key = (N, device) if is_static else (coords.shape, device)
        
        if cache_key in self._knn_cache:
            res = self._knn_cache[cache_key]
            if is_static and res.shape[0] == 1 and B > 1:
                return res.expand(B, -1, -1)
            return res

        # 2. Compute k-NN
        # If static, only compute for the first sample
        calc_coords = coords[0:1] if is_static else coords
        calc_B = calc_coords.shape[0]
        
        # Pre-allocate result tensor
        res_idx = torch.empty((calc_B, N, self.k), dtype=torch.long, device=device)
        
        # Chunking to avoid OOM on GPU
        # Each chunk computes distances from [B, chunk_size, 3] to [B, N, 3]
        with torch.no_grad():
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                
                # Query points: [B, M, 3]
                q_coords = calc_coords[:, i:end_i, :]
                
                # Compute distances: [B, M, N]
                # Using torch.cdist is highly optimized on GPU
                dists = torch.cdist(q_coords, calc_coords)
                
                # Top-k: [B, M, k+1] (including self)
                # largest=False for smallest distances
                _, idx_chunk = torch.topk(dists, k=self.k + 1, dim=-1, largest=False)
                
                # Remove self-loop (first neighbor is usually self with dist=0)
                # We take 1:k+1
                res_idx[:, i:end_i, :] = idx_chunk[:, :, 1:]
                
                del dists, idx_chunk
        
        # 3. Cache Management
        self._knn_cache[cache_key] = res_idx
        
        if is_static and B > 1:
            return res_idx.expand(B, -1, -1)
            
        return res_idx

