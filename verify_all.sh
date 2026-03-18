#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# GeoMamba-Flow 重构验证脚本
# 用法：在 conda 环境中运行：
#   conda activate torch-2.0-env
#   bash verify_all.sh
# ═══════════════════════════════════════════════════════════════════════════════
set -e
cd /gpfs/work/aac/haiyangjin24/GeoMamba_Flow

echo "====== Step 1: 语法检查（无需 GPU）======"
python - << 'PYEOF'
import ast, sys

files = [
    'src/models/geomamba_3d.py',
    'src/models/flow.py',
    'src/utils/hilbert_cpp.py',
    'scripts/train_3d.py',
]
for f in files:
    with open(f) as fh:
        ast.parse(fh.read())
    print(f"  [OK] {f}")
print("Syntax OK")
PYEOF

echo ""
echo "====== Step 2: C++ 扩展编译 + Hilbert 正确性验证 ======"
python - << 'PYEOF'
import sys, time, math
sys.path.insert(0, 'src')

from utils.hilbert_cpp import get_hilbert_indices_3d_cpp
import torch

for D in [16, 32]:
    t0 = time.time()
    fi, ui = get_hilbert_indices_3d_cpp(D, D, D)
    elapsed = time.time() - t0
    N = D**3
    # 双射验证
    assert fi.unique().shape[0] == N,  f"D={D}: not bijection"
    # 互逆验证
    orig = torch.arange(N)
    assert torch.all(orig[fi][ui] == orig), f"D={D}: not inverse"
    print(f"  [OK] D={D} ({N} pts): {elapsed*1000:.0f}ms, bijection=✓, inverse=✓")

print("C++ Hilbert OK")
PYEOF

echo ""
echo "====== Step 3: SpectralTKELoss 数值验证 ======"
python - << 'PYEOF'
import sys
sys.path.insert(0, 'src')
import torch
from models.flow import SpectralTKELoss

fn = SpectralTKELoss(lambda_spec=1.0, k_low=30.0, k_high=100.0, w_low=10.0, alpha=0.01)
pred   = torch.randn(1, 5, 64, 64, 64)
target = torch.randn(1, 5, 64, 64, 64)
loss = fn(pred, target)
assert torch.isfinite(loss) and loss.item() > 0, f"loss={loss}"
print(f"  [OK] SpectralTKELoss = {loss.item():.6f} (finite, positive)")

# 验证 lambda_spec=0 时为零
fn_zero = SpectralTKELoss(lambda_spec=0.0)
loss_z  = fn_zero(pred, target)
assert loss_z.item() == 0.0, f"expect 0, got {loss_z}"
print(f"  [OK] lambda_spec=0 => loss=0.0")
PYEOF

echo ""
echo "====== Step 4: get_hilbert_indices_3d（含 C++ + Z-Order fallback）======"
python - << 'PYEOF'
import sys
sys.path.insert(0, 'src')
import torch
from models.geomamba_3d import get_hilbert_indices_3d

fi, ui = get_hilbert_indices_3d(16, 16, 16)
N = 16**3
assert fi.unique().shape[0] == N
assert torch.all(torch.arange(N)[fi][ui] == torch.arange(N))
print(f"  [OK] get_hilbert_indices_3d(16,16,16): shape={fi.shape}, bijection=✓")
PYEOF

echo ""
echo "✅ 所有验证通过！可以开始训练。"
echo ""
echo "── 启动 Hilbert + SpectralTKELoss 消融实验（单卡）──"
echo "python scripts/train_3d.py \\"
echo "  --data_path data/3D_CFD/3D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_Train.hdf5 \\"
echo "  --output_dir checkpoints_hilbert_spec_ablation \\"
echo "  --batch_size 1 --accum_steps 4 --epochs 100 \\"
echo "  --scan_type bimamba_hilbert \\"
echo "  --lambda_spec 1.0 --k_low 30 --k_high 100 --spec_w_low 10.0 --spec_alpha 0.01 \\"
echo "  --crop_size 64 64 64 --hard_constraint --no_amp --independent"
