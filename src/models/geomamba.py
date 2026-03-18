import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math

# --- 优先使用官方封装库 ---
try:
    from mamba_ssm import Mamba as MambaOfficial
    HAS_MAMBA = True
except (ImportError, OSError) as e:
    print(f"Warning: mamba_ssm could not be imported ({e}). Using Fallback implementation.")
    HAS_MAMBA = False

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
        h = dA[:, t] * h + dB[:, t] * x_unsqueezed[:, t]
        y[:, t] = torch.sum(h * C_unsqueezed[:, t], dim=-1)
    
    return y + x * D

class MambaFallback(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        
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
        dt, B, C = torch.split(dt_bc, [self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        
        # 预计算
        A = -torch.exp(self.A_log) # [D, N]
        dA = torch.exp(dt.unsqueeze(-1) * A.view(1, 1, self.d_inner, self.d_state))
        dB = dt.unsqueeze(-1) * B.unsqueeze(2)
        
        # 使用 JIT 优化的扫描
        y = selective_scan_fallback(x, dA, dB, C, self.D)
        
        return self.out_proj(y * F.silu(res))

class GeoMambaBlock(nn.Module):
    """
    几何感知 Mamba 块：封装了 LayerNorm 与 Mamba 核心层。
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if HAS_MAMBA:
            self.mamba = MambaOfficial(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        else:
            self.mamba = MambaFallback(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # 残差连接与归一化
        return x + self.mamba(self.norm(x))

class GeoMambaEncoder(nn.Module):
    """
    GeoMamba 编码器：将物理特征与度量张量信息融合，并通过多层 Mamba 提取几何上下文。
    """
    def __init__(self, input_dim, d_model, n_layers, d_state=16):
        super().__init__()
        self.metric_dim = 16 
        self.feature_dim = d_model - self.metric_dim
        
        # 封装线性映射
        self.input_proj = nn.Linear(input_dim, self.feature_dim)
        self.metric_proj = nn.Linear(1, self.metric_dim)
        
        # 堆叠 Mamba 层
        self.layers = nn.ModuleList([
            GeoMambaBlock(d_model=d_model, d_state=d_state)
            for _ in range(n_layers)
        ])
        self.norm_f = nn.LayerNorm(d_model)

    def forward(self, x, metric):
        """
        Args:
            x: [B, L, input_dim] 排序后的物理特征与坐标
            metric: [B, L, 1] 几何度量 (如 sqrt(g_ii))
        """
        # 利用 einops 进行特征融合
        x_emb = self.input_proj(x)
        m_emb = self.metric_proj(metric)
        
        # 拼接特征与度量嵌入
        combined = torch.cat([x_emb, m_emb], dim=-1)
        
        # 顺序处理 Mamba 层
        for layer in self.layers:
            combined = layer(combined)
            
        return self.norm_f(combined)
