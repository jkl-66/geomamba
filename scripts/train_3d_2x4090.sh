#!/bin/bash

# GeoMamba 3D Training Script for Dual RTX 4090
# 优化配置以充分利用双卡性能

# 设置可见的 GPU（双卡 4090）
export CUDA_VISIBLE_DEVICES=0,1

# 检查 GPU 是否可用
echo "Checking available GPUs..."
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 数据路径（请根据实际情况修改）
DATA_PATH="/path/to/your/data.h5"
OUTPUT_DIR="./checkpoints_2x4090"

# 双卡训练参数配置
# 4090 显存较大（24GB），可以使用较大的 batch size
BATCH_SIZE=2           # 每卡 batch size（4090 可以支持更大）
ACCUM_STEPS=2          # 梯度累积步数（等效 batch = 2*2*2 = 8）
EPOCHS=200
LR=1e-3                # 学习率
WEIGHT_DECAY=1e-4

# 模型配置
EMBED_DIM=96
DEPTHS="2 2 2 2"
PATCH_SIZE=4
D_STATE=16

# 课程学习配置（加速收敛）
WARMUP_EPOCH=30
RAMPUP_EPOCH=100
W_GRAD=0.1

# 损失函数配置
LAMBDA_SPEC=0.5        # Spectral loss 权重
K_LOW=30.0
K_HIGH=100.0
SPEC_ALPHA=0.01
SPEC_W_LOW=10.0

# 物理损失权重
W_CONT=1.0
W_MOM=1.0
W_PRES=0.0
W_RHO=1.0
W_DATA=1.0

# 数据配置
CROP_SIZE="64 64 64"   # 训练时随机裁剪尺寸
STRIDE=1

# 验证和早停
VAL_FREQ=5             # 每 5 个 epoch 验证一次
EARLY_STOP_PATIENCE=20 # 20 次无改进则停止

# 扫描类型（可选项：bimamba_z_order, bimamba_hilbert）
SCAN_TYPE="bimamba_z_order"

# 其他配置
NO_CHECKPOINT=false    # 是否禁用 gradient checkpointing（节省显存但增加计算）
HARD_CONSTRAINT=false  # 是否启用硬约束
NO_AMP=false           # 是否禁用混合精度训练（4090 支持 BF16，建议启用）

echo "=========================================="
echo "GeoMamba 3D Training - Dual RTX 4090"
echo "=========================================="
echo "Configuration:"
echo "  GPUs: 2x RTX 4090"
echo "  Batch Size per GPU: ${BATCH_SIZE}"
echo "  Gradient Accum Steps: ${ACCUM_STEPS}"
echo "  Effective Batch Size: $((BATCH_SIZE * 2 * ACCUM_STEPS))"
echo "  Embed Dim: ${EMBED_DIM}"
echo "  Learning Rate: ${LR}"
echo "  Epochs: ${EPOCHS}"
echo "  Scan Type: ${SCAN_TYPE}"
echo "  Spectral Loss Weight: ${LAMBDA_SPEC}"
echo "=========================================="

# 启动双卡 DDP 训练
# 使用 torchrun 启动分布式训练
echo "Starting training..."

torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="localhost" \
    --master_port=29500 \
    scripts/train_3d_optimized.py \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size ${BATCH_SIZE} \
    --accum_steps ${ACCUM_STEPS} \
    --epochs ${EPOCHS} \
    --lr ${LR} \
    --weight_decay ${WEIGHT_DECAY} \
    --embed_dim ${EMBED_DIM} \
    --depths ${DEPTHS} \
    --patch_size ${PATCH_SIZE} \
    --d_state ${D_STATE} \
    --crop_size ${CROP_SIZE} \
    --stride ${STRIDE} \
    --warmup_epoch ${WARMUP_EPOCH} \
    --rampup_epoch ${RAMPUP_EPOCH} \
    --w_grad ${W_GRAD} \
    --lambda_spec ${LAMBDA_SPEC} \
    --k_low ${K_LOW} \
    --k_high ${K_HIGH} \
    --spec_alpha ${SPEC_ALPHA} \
    --spec_w_low ${SPEC_W_LOW} \
    --w_cont ${W_CONT} \
    --w_mom ${W_MOM} \
    --w_pres ${W_PRES} \
    --w_rho ${W_RHO} \
    --w_data ${W_DATA} \
    --scan_type ${SCAN_TYPE} \
    --val_freq ${VAL_FREQ} \
    --early_stop_patience ${EARLY_STOP_PATIENCE} \
    $([ "${NO_CHECKPOINT}" = "true" ] && echo "--no_checkpoint") \
    $([ "${HARD_CONSTRAINT}" = "true" ] && echo "--hard_constraint") \
    $([ "${NO_AMP}" = "true" ] && echo "--no_amp")

echo "Training completed!"
