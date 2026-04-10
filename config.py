# =========================
# 基础训练参数
# =========================
batch_size = 64
learning_rate = 0.001
epochs = 30

# =========================
# 数据加载
# =========================
num_workers = 2
pin_memory = True

# =========================
# 学习率调度器
# =========================
step_size = 10
gamma = 0.5

# =========================
# Early Stopping
# =========================
patience = 5

# =========================
# 模型选择（🔥核心）
# =========================
model_name = "resnet"   # "cnn" 或 "resnet"

# =========================
# 路径
# =========================
checkpoint_dir = "checkpoints"
model_save_path = f"{checkpoint_dir}/best_model.pth"

output_dir = f"outputs/{model_name}"

# 确保输出目录存在
import os
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

loss_curve_path = f"{output_dir}/loss_curve.png"
acc_curve_path = f"{output_dir}/accuracy_curve.png"
cm_path = f"{output_dir}/confusion_matrix.png"

# =========================
# 随机种子
# =========================
seed = 42