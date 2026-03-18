import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from einops import rearrange, repeat
import math
import numpy as np


# --- 优先使用官方封装库 ---
try:
    from mamba_ssm import Mamba as MambaOfficial
    HAS_MAMBA = True
except (ImportError, OSError) as e:
    print(f"Warning: mamba_ssm could not be imported ({e}). Using Fallback implementation.")
    HAS_MAMBA = False

class ResBlock3D(nn.Module):
    """
    Simple 3D ResBlock for U-Net Encoder/Decoder.
    """
    def __init__(self, channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=kernel_size, padding=padding)
        self.bn1 = nn.GroupNorm(8, channels)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=kernel_size, padding=padding)
        self.bn2 = nn.GroupNorm(8, channels)

    def forward(self, x):
        res = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return self.act(x + res)

class Encoder3D(nn.Module):
    """
    Hierarchical 3D Encoder.
    """
    def __init__(self, in_chans, embed_dim):
        super().__init__()
        # Stage 1: Full Res
        self.conv_in = nn.Conv3d(in_chans, embed_dim // 4, kernel_size=3, padding=1)
        self.res1 = ResBlock3D(embed_dim // 4)
        
        # Stage 2: 1/2 Res
        self.down1 = nn.Conv3d(embed_dim // 4, embed_dim // 2, kernel_size=3, stride=2, padding=1)
        self.res2 = ResBlock3D(embed_dim // 2)
        
        # Stage 3: 1/4 Res
        self.down2 = nn.Conv3d(embed_dim // 2, embed_dim, kernel_size=3, stride=2, padding=1)
        self.res3 = ResBlock3D(embed_dim)
        
    def forward(self, x):
        # x: [B, C, D, H, W]
        x1 = self.conv_in(x)
        x1 = self.res1(x1) # Skip 1 [B, C/4, D, H, W]
        
        x2 = self.down1(x1)
        x2 = self.res2(x2) # Skip 2 [B, C/2, D/2, H/2, W/2]
        
        x3 = self.down2(x2)
        x3 = self.res3(x3) # Bottleneck Input [B, C, D/4, H/4, W/4]
        
        return x3, x2, x1

class Decoder3D(nn.Module):
    """
    Hierarchical 3D Decoder with Skip Connections.
    """
    def __init__(self, embed_dim):
        super().__init__()
        
        # Stage 3 -> 2
        self.up1 = nn.ConvTranspose3d(embed_dim, embed_dim // 2, kernel_size=2, stride=2)
        self.fuse1 = nn.Sequential(
            nn.Conv3d(embed_dim, embed_dim // 2, kernel_size=3, padding=1), # Cat (C/2 + C/2) -> C/2
            ResBlock3D(embed_dim // 2)
        )
        
        # Stage 2 -> 1
        self.up2 = nn.ConvTranspose3d(embed_dim // 2, embed_dim // 4, kernel_size=2, stride=2)
        self.fuse2 = nn.Sequential(
            nn.Conv3d(embed_dim // 2, embed_dim // 4, kernel_size=3, padding=1), # Cat (C/4 + C/4) -> C/4
            ResBlock3D(embed_dim // 4)
        )
        
        # Final Projection
        self.final_proj = nn.Conv3d(embed_dim // 4, embed_dim, kernel_size=3, padding=1)
        
    def forward(self, x, skip2, skip1):
        # x: [B, C, D/4, H/4, W/4]
        
        # Up 1
        x = self.up1(x) # [B, C/2, D/2, H/2, W/2]
        x = torch.cat([x, skip2], dim=1) # [B, C, ...]
        x = self.fuse1(x) # [B, C/2, ...]
        
        # Up 2
        x = self.up2(x) # [B, C/4, D, H, W]
        x = torch.cat([x, skip1], dim=1) # [B, C/2, ...]
        x = self.fuse2(x) # [B, C/4, ...]
        
        # Final
        x = self.final_proj(x) # [B, C, D, H, W]
        return x

@torch.jit.script
def selective_scan_fallback(x, dA, dB, C, D):
    """
    使用 JIT 优化的顺序扫描循环。
    """
    b, l, d = x.shape
    _, _, _, n = dA.shape
    
    h = torch.zeros(b, d, n, device=x.device, dtype=x.dtype)
    y = torch.empty_like(x)
    
    # 预先 unsqueeze 以匹配维度
    C_unsqueezed = C.unsqueeze(2) # [B, L, 1, N]
    x_unsqueezed = x.unsqueeze(-1) # [B, L, D, 1]
    
    for t in range(l):
        # 显式使用乘法广播以提高数值稳定性
        # 进一步防止梯度爆炸：对中间状态 h 进行裁剪
        h = dA[:, t] * h + (dB[:, t] * x_unsqueezed[:, t])
        h = torch.clamp(h, min=-1e5, max=1e5)
        y[:, t] = torch.sum(h * C_unsqueezed[:, t], dim=-1)
    
    return y + (x * D.unsqueeze(0).unsqueeze(0))

class MambaFallback(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        
        # dt_rank calculation (matching mamba_ssm)
        self.dt_rank = math.ceil(d_model / 16)
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        
        # x_proj projects to [dt, B, C]
        # B, C have shape d_state
        # dt has shape dt_rank
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        
        # dt_proj projects from dt_rank to d_inner
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        # S6 参数初始化
        A = repeat(torch.arange(1, d_state + 1), 'n -> d n', d=self.d_inner).float()
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: [B, L, D]
        b, l, _ = x.shape
        x_and_res = self.in_proj(x)
        x, res = x_and_res.split(self.d_inner, dim=-1)
        
        # 卷积分支
        x = rearrange(x, 'b l d -> b d l')
        x = self.conv1d(x)[:, :, :l]
        x = rearrange(x, 'b d l -> b l d')
        x = F.silu(x)
        
        # 选择性扫描 (S6) 核心逻辑
        dt_bc = self.x_proj(x)
        dt, B, C = torch.split(dt_bc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        
        dt = F.softplus(self.dt_proj(dt))
        
        # 预计算
        A = -torch.exp(self.A_log) # [D, N]
        
        # 优化：dA 维度对齐与 dB 显式广播，避免数值溢出
        dA = torch.exp(dt.unsqueeze(-1) * A.view(1, 1, self.d_inner, self.d_state)) # [B, L, D, N]
        dB = dt.unsqueeze(-1) * B.unsqueeze(2) # [B, L, 1, N]
        
        # 使用 JIT 优化的扫描
        y = selective_scan_fallback(x, dA, dB, C, self.D)
        
        # 限制输出范围以防止 NaN
        y = torch.clamp(y, min=-1e6, max=1e6)
        
        return self.out_proj(y * F.silu(res))

class PatchEmbed3D(nn.Module):
    """
    3D Image to Patch Embedding
    """
    def __init__(self, patch_size=4, in_chans=5, embed_dim=96):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size, patch_size)
        self.patch_size = patch_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask=None):
        # x: [B, C, D, H, W]
        # mask: [B, 1, D, H, W] or None. 1 indicates boundary (to be zeroed/filled), 0 indicates fluid.
        
        if mask is not None:
            # Hard Boundary Filling: Explicitly fill values at walls to 0 before convolution
            # This ensures the convolution padding doesn't pick up non-physical values
            # and that the boundary condition is respected at the input level.
            # Assuming BC value is 0 for simplicity (No-slip). 
            # If BC is non-zero, we would need (x * (1-mask) + bc_val * mask).
            x = x * (1.0 - mask)
            
        x = self.proj(x) # [B, Embed, D', H', W']
        x = rearrange(x, 'b c d h w -> b d h w c')
        return self.norm(x)

@torch.jit.script
def scan_z_order_3d(x):
    """
    Apply 3D Z-order (Morton) scan to flatten [B, D, H, W, C] -> [B, L, C]
    This implementation computes indices on the fly. For fixed size, caching is better.
    """
    B, D, H, W, C = x.shape
    
    # Generate grid of coordinates
    # We assume D, H, W are powers of 2 for perfect Z-order, or we just use sorting for general case.
    # Morton code interleaves bits. 
    # To keep it simple and differentiable-friendly (no bit ops on floats), we just use argsort of computed morton codes.
    # But for speed, we should cache the permutation index.
    
    device = x.device
    
    # Create meshgrid
    # We use cache check in the module, here we just compute indices
    # Since we can't easily cache inside a functional interface without passing state,
    # we will implement the logic inside the Block or a helper class.
    # This function is a placeholder for the logic.
    pass

def get_z_order_indices_3d(D, H, W, device):
    """预计算 Z-Order (Morton) 3D 展平索引。"""
    z = torch.arange(D, device=device, dtype=torch.int32)
    y = torch.arange(H, device=device, dtype=torch.int32)
    x = torch.arange(W, device=device, dtype=torch.int32)

    Z, Y, X = torch.meshgrid(z, y, x, indexing='ij')
    Z = Z.flatten()
    Y = Y.flatten()
    X = X.flatten()

    def spread_bits(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v <<  8)) & 0x0300F00F
        v = (v | (v <<  4)) & 0x030C30C3
        v = (v | (v <<  2)) & 0x09249249
        return v

    code = spread_bits(Z) | (spread_bits(Y) << 1) | (spread_bits(X) << 2)
    return torch.argsort(code)


def get_hilbert_indices_3d(D, H, W):
    """
    预计算 3D Hilbert Curve 展平与还原索引。

    优先使用 C++ 扩展（Skilling 2004，正确且快速，首次编译约 10s）；
    若编译环境不可用，自动回退到 Z-Order（同属空间填充曲线族，毫秒级）。

    进程级内存缓存：同一进程内重复调用零开销。

    Returns:
        flatten_idx   : LongTensor [D*H*W]  raster -> 曲线顺序置换
        unflatten_idx : LongTensor [D*H*W]  曲线顺序 -> raster 逆置换
    """
    key = (D, H, W)
    if key in _HILBERT_CACHE:
        return _HILBERT_CACHE[key]

    try:
        # 优先路径：C++ 扩展（Skilling 2004，数学严格正确）
        from utils.hilbert_cpp import get_hilbert_indices_3d_cpp
        fi, ui = get_hilbert_indices_3d_cpp(D, H, W)
    except Exception:
        # Fallback：Z-Order（同属空间填充曲线，位运算向量化，毫秒级）
        fi = get_z_order_indices_3d(D, H, W, device=torch.device('cpu'))
        ui = torch.argsort(fi).long()

    _HILBERT_CACHE[key] = (fi, ui)
    return fi, ui


_HILBERT_CACHE: dict = {}  # 进程级内存缓存






class GeoMambaBlock3D(nn.Module):
    """
    3D Geometric Mamba Block，支持 Z-Order 与 Hilbert Curve 双向扫描。
    Hilbert 索引在 __init__ 中预计算并注册为不可训练 buffer，
    forward() 中通过简单索引操作完成序列重排，零动态计算开销。
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 scan_type='forward', grid_size=(16, 16, 16)):
        """
        Args:
            grid_size: Encoder 降采样后 Bottleneck 的空间分辨率 (D/4, H/4, W/4)。
                       仅在 scan_type 包含 'hilbert' 时使用。
        """
        super().__init__()
        use_mamba_official = HAS_MAMBA and torch.cuda.is_available()

        if use_mamba_official:
            self.mamba = MambaOfficial(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        else:
            self.mamba = MambaFallback(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

        # 核心优化：使用 LayerNorm 替代 GroupNorm，并在 sequence 维度上应用，增强数值稳定性
        self.norm = nn.LayerNorm(d_model)
        self.scan_type = scan_type

        # --- Z-Order 懒惰缓存（兼容旧逻辑）---
        self.perm_indices = None
        self.inv_indices = None

        # --- Hilbert Curve 静态索引 buffer（核心优化）---
        # 在 __init__ 中一次性计算，注册为 buffer 随模型保存/迁移设备
        if 'hilbert' in scan_type:
            D, H, W = grid_size
            flatten_idx, unflatten_idx = get_hilbert_indices_3d(D, H, W)
            self.register_buffer('hilbert_flatten_idx', flatten_idx)
            self.register_buffer('hilbert_unflatten_idx', unflatten_idx)
        else:
            self.hilbert_flatten_idx = None
            self.hilbert_unflatten_idx = None

    def forward(self, x):
        # x: [B, D, H, W, C] (if from outside) or [B, L, C] (if flattened)
        
        # Mamba Bottleneck expects flattened input [B, L, C]
        if x.dim() == 3:
            B, L, C = x.shape
            
            # 使用 LayerNorm 进行规范化 [B, L, C]
            x_flat = self.norm(x)
            
            # 空间尺寸推断（假设立方体）
            D = int(round(L**(1/3)))
            H = D
            W = D
            
        else:
            # [B, D, H, W, C]
            B, D, H, W, C = x.shape
            L = D * H * W
            
            # [B, D, H, W, C] -> [B, L, C]
            x_flat = x.reshape(B, L, C)
            x_flat = self.norm(x_flat)

        # Apply Mamba Scan
        if self.scan_type == 'forward':
            out = self.mamba(x_flat)
            
        elif self.scan_type == 'bidirectional':
            out_fwd = self.mamba(x_flat)
            
            x_flat_bwd = torch.flip(x_flat, [1])
            out_bwd = self.mamba(x_flat_bwd)
            out_bwd = torch.flip(out_bwd, [1])
            
            out = (out_fwd + out_bwd) / 2
             
        elif self.scan_type == 'z_order':
            if self.perm_indices is None or self.perm_indices.size(0) != L:
                self.perm_indices = get_z_order_indices_3d(D, H, W, x.device)
                self.inv_indices = torch.argsort(self.perm_indices)
            
            x_z = x_flat[:, self.perm_indices, :]
            out_z = self.mamba(x_z)
            out = out_z[:, self.inv_indices, :] # Unshuffle
            
        elif self.scan_type == 'bidirectional_z_order':
            if self.perm_indices is None or self.perm_indices.size(0) != L:
                self.perm_indices = get_z_order_indices_3d(D, H, W, x.device)
                self.inv_indices = torch.argsort(self.perm_indices)
            
            x_z = x_flat[:, self.perm_indices, :]
            
            # Forward Z-Order
            out_z_fwd = self.mamba(x_z)
            
            # Backward Z-Order
            x_z_bwd = torch.flip(x_z, [1])
            out_z_bwd = self.mamba(x_z_bwd)
            out_z_bwd = torch.flip(out_z_bwd, [1])
            
            out_z = (out_z_fwd + out_z_bwd) / 2
            out = out_z[:, self.inv_indices, :]
        elif self.scan_type == 'bimamba_z_order':
            # Z-Order 双向扫描（懒惰缓存，兼容旧权重）
            if self.perm_indices is None or self.perm_indices.size(0) != L:
                self.perm_indices = get_z_order_indices_3d(D, H, W, x.device)
                self.inv_indices = torch.argsort(self.perm_indices)

            x_z = x_flat[:, self.perm_indices, :]
            out_z_fwd = self.mamba(x_z)
            x_z_bwd = torch.flip(x_z, [1])
            out_z_bwd = self.mamba(x_z_bwd)
            out_z_bwd = torch.flip(out_z_bwd, [1])
            out_z = (out_z_fwd + out_z_bwd) / 2
            out = out_z[:, self.inv_indices, :]

        elif self.scan_type == 'bimamba_hilbert':
            # Hilbert Curve 双向扫描（静态 buffer，零动态计算开销）
            # flatten_idx / unflatten_idx 已在 __init__ 中预计算并注册为 buffer
            if self.hilbert_flatten_idx is None or self.hilbert_flatten_idx.size(0) != L:
                # 尺寸不匹配时的安全 fallback（不应发生，仅防御）
                self.perm_indices = get_z_order_indices_3d(D, H, W, x.device)
                self.inv_indices = torch.argsort(self.perm_indices)
                x_h = x_flat[:, self.perm_indices, :]
                inv = self.inv_indices
            else:
                x_h = x_flat[:, self.hilbert_flatten_idx, :]   # 3D -> 1D Hilbert 顺序
                inv = self.hilbert_unflatten_idx

            # 双向扫描：保持与 bimamba_z_order 相同的逻辑
            out_h_fwd = self.mamba(x_h)
            x_h_bwd = torch.flip(x_h, [1])
            out_h_bwd = self.mamba(x_h_bwd)
            out_h_bwd = torch.flip(out_h_bwd, [1])
            out_h = (out_h_fwd + out_h_bwd) / 2
            out = out_h[:, inv, :]                              # 1D Hilbert -> 3D raster 顺序

        else:  # Default fallback
            out = self.mamba(x_flat)
        
        # Residual connection
        # If input was 5D, reshape output back to 5D
        if x.dim() == 5:
            out = out.view(B, D, H, W, C)
            
        return out + x 

from models.boundary import HelmholtzHead3D, HardBCEnforcer3D

class GeoMamba3D(nn.Module):
    def __init__(self, 
                 in_chans=5, 
                 patch_size=4, 
                 embed_dim=96, 
                 depths=[2, 2, 2, 2], 
                 d_state=16,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 use_checkpoint=True,
                 scan_type='z_order',
                 hard_constraint=False,
                 phys_chans=5): # Default physical channels (rho, u, v, w, p)
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.hard_constraint = hard_constraint
        self.phys_chans = phys_chans
        
        # U-Mamba Components
        self.encoder = Encoder3D(in_chans=in_chans, embed_dim=embed_dim)
        
        # 计算 Bottleneck 的空间分辨率（Encoder 下采样 4 倍）
        # 注意：此处暂用占位值，Hilbert buffer 将在首次 forward 时按实际输入尺寸懒推断
        # 若要在 __init__ 时直接分配正确 buffer，需在外部传入 input_size 参数
        # 此处采用保守策略：Hilbert block 的 grid_size 为 (16, 16, 16)（对应 64^3 / 4）
        bottleneck_grid = (16, 16, 16)  # 64/4 = 16

        # Mamba Bottleneck
        self.layers = nn.ModuleList()
        for i in range(sum(depths)):
            self.layers.append(
                GeoMambaBlock3D(
                    d_model=embed_dim,
                    d_state=d_state,
                    scan_type=scan_type,
                    grid_size=bottleneck_grid
                )
            )
            
        self.norm = nn.GroupNorm(num_groups=8, num_channels=embed_dim)
        
        self.decoder = Decoder3D(embed_dim=embed_dim)
        
        # Projection Heads
        # Output Conservative Variables: [rho, m_x, m_y, m_z, E]
        # m = rho * u
        # E = p/(gamma-1) + 0.5*rho*|u|^2
        
        # Momentum Head (3 channels)
        self.head_vp = HelmholtzHead3D(in_chans=embed_dim) 
        # Scalar Head (2 channels: rho, E)
        self.head_scalars = nn.Conv3d(embed_dim, 2, kernel_size=1) 
            
        # Hard BC Output Enforcer for Scalars only (optional)
        self.bc_enforcer = HardBCEnforcer3D(bc_value=0.0)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # 缩减初始权重范围，防止初始输出过大
            torch.nn.init.trunc_normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.GroupNorm):
             # GroupNorm has weight and bias too
             nn.init.constant_(m.bias, 0)
             nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            # 使用更保守的初始化
            torch.nn.init.trunc_normal_(m.weight, std=math.sqrt(1.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, mask=None, use_hard_constraint=None):
        # x: [B, C, D, H, W]
        # mask: [B, 1, D, H, W] - Optional boundary mask (1=boundary, 0=fluid)
        # use_hard_constraint: DEPRECATED/IGNORED. Architecture is unified.

        B, C, D, H, W = x.shape
        
        # 数值稳定性：对输入进行裁剪，防止异常大的数值进入网络
        x = torch.clamp(x, min=-10.0, max=10.0)
        
        # Apply Hard Boundary Filling at Input (Before Convolution)
        if mask is not None:
            # We create a new tensor here to avoid modifying x in-place, which might confuse autograd
            # if x was a view or part of a graph (though usually input is a leaf or detach).
            # But let's be safe.
            if self.phys_chans is not None and self.phys_chans < C:
                x_phys = x[:, :self.phys_chans] * (1.0 - mask)
                x_aux = x[:, self.phys_chans:]
                x = torch.cat([x_phys, x_aux], dim=1)
            else:
                x = x * (1.0 - mask)

        # U-Mamba Encoder
        # x3: Bottleneck [B, Embed, D/4, H/4, W/4]
        # x2: Skip 2 [B, Embed/2, D/2, H/2, W/2]
        # x1: Skip 1 [B, Embed/4, D, H, W]
        x3, x2, x1 = self.encoder(x)
        
        # Mamba Bottleneck
        curr = rearrange(x3, 'b c d h w -> b (d h w) c') # Flatten
        for layer in self.layers:
            curr = layer(curr)
        
        # Norm
        curr = rearrange(curr, 'b (d h w) c -> b c d h w', d=x3.shape[2], h=x3.shape[3], w=x3.shape[4])
        if isinstance(self.norm, nn.GroupNorm):
             curr = self.norm(curr)
        else:
             curr = rearrange(curr, 'b c d h w -> b d h w c')
             curr = self.norm(curr)
             curr = rearrange(curr, 'b d h w c -> b c d h w')
             
        # U-Mamba Decoder
        curr = self.decoder(curr, x2, x1) # [B, Embed, D, H, W]
        
        # Prediction Heads (Conservative Variables)
        # Momentum Potential (Psi) -> Momentum (m)
        momentum, psi, phi = self.head_vp(curr, mask=mask) # [B, 3, D, H, W]
        
        # Scalar Head -> rho, E
        scalars = self.head_scalars(curr) # [B, 2, D, H, W]
        rho_cons = scalars[:, 0:1]
        E_cons = scalars[:, 1:2]
        
        # Convert Conservative -> Primitive
        # 1. Density: rho = Softplus(rho_cons) to ensure positive
        rho = F.softplus(rho_cons) + 1e-6
        
        # 2. Velocity: u = m / rho
        # 数值稳定性：使用带 epsilon 的除法，并裁剪速度范围（防止激波附近数值爆炸）
        vel = momentum / (rho + 1e-4)
        vel = torch.clamp(vel, min=-2.0, max=2.0)
        
        # 3. Pressure: E = p/(gamma-1) + 0.5*rho*u^2
        # => p = (gamma-1) * (E - 0.5*rho*u^2)
        # E must be sufficient to cover kinetic energy.
        # E_cons predicted by network is Total Energy density.
        # We ensure E > 0.5*rho*u^2 by predicting Internal Energy I instead?
        # "Academician" said: "Directly predict [rho, m, E]... then back-calculate P".
        # Let's trust the network to learn E > Kinetic.
        
        # Gamma for ideal gas (air) = 1.4
        gamma = 1.4
        kinetic_energy = 0.5 * rho * torch.sum(vel**2, dim=1, keepdim=True)
        
        # E_cons from network might be negative if just Linear. 
        # Total Energy should be positive.
        E = F.softplus(E_cons) + 1e-4
        
        # Calculate Pressure
        # To avoid negative pressure during early training causing NaN:
        internal_energy = E - kinetic_energy
        
        # Softplus to prevent negative pressure (numerical stability) instead of ReLU
        # Avoid "Dead ReLU" problem in early training
        p = (gamma - 1.0) * F.softplus(internal_energy)
        
        # 数值稳定性：裁剪输出范围
        rho = torch.clamp(rho, min=0.1, max=5.0)
        p = torch.clamp(p, min=0.1, max=5.0)
        
        # Combine outputs: rho, u, v, w, p
        out = torch.cat([rho, vel, p], dim=1)
        
        return out
        # Or let network learn. For safety, we can apply hard mask on scalars if we know BC is 0 or fixed.
        # Assuming scalars are rho, p. Their BCs are usually Neumann (grad=0).
        # Hard masking sets VALUE to 0 (Dirichlet). This is wrong for rho/p (e.g. pressure is not 0 at wall).
        # So we skip BC enforcer for scalars unless explicitly requested.
        # The user concern was about u Hard Masking causing divergence sources.
        # We solved that by moving masking to Psi.
        
        out = torch.cat([scalars[:, 0:1], vel, scalars[:, 1:2]], dim=1) # [rho, u, v, w, p]
         
        return out

def inflate_weights_2d_to_3d(model_3d, state_dict_2d):
    """
    Inflate 2D GeoMamba weights to 3D.
    Strategy:
    1. Linear/LayerNorm/Mamba (SSM) weights: Directly copy (shapes are D_model dependent, not spatial).
    2. PatchEmbed (Conv3d): Inflate Conv2d weights by repeating along Depth and normalizing.
    """
    model_3d_dict = model_3d.state_dict()
    
    for k, v in state_dict_2d.items():
        if k not in model_3d_dict:
            continue
            
        v_3d = model_3d_dict[k]
        
        if v.shape == v_3d.shape:
            model_3d_dict[k].copy_(v)
        
        # Patch Embed: Conv2d -> Conv3d
        elif 'patch_embed.proj.weight' in k:
            # v: [Out, In, H, W]
            # v_3d: [Out, In, D, H, W]
            d_kernel = v_3d.shape[2]
            # Repeat along depth
            v_inflated = v.unsqueeze(2).repeat(1, 1, d_kernel, 1, 1)
            # Normalize to preserve variance
            v_inflated = v_inflated / d_kernel
            model_3d_dict[k].copy_(v_inflated)
            
        else:
            print(f"Skipping {k}: Shape mismatch {v.shape} vs {v_3d.shape}")
            
    model_3d.load_state_dict(model_3d_dict)
    print("2D to 3D weight inflation completed.")

