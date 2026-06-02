import os
from datetime import datetime

# =========================
# 1. Training Config
# =========================
batch_size = 64
learning_rate = 0.001
epochs = 30

# =========================
# 2. DataLoader Config
# =========================
num_workers = 2
pin_memory = False

# =========================
# 3. Scheduler Config
# =========================
step_size = 10
gamma = 0.5

# =========================
# 4. Early Stopping Config
# =========================
patience = 5

# =========================
# 5. Dataset Config
#数据集路径，表示当前工作目录下
# =========================
data_dir = "./data"

mean = (0.4914, 0.4822, 0.4465)
std  = (0.2023, 0.1994, 0.2010)

#以后改不同数据集的分类数只需要修改num_classes就行了
classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]
num_classes = len(classes)
# =========================
# 6. Model Config
# =========================
model_name = "resnet"

use_pretrained =False
#显示模型版本
model_version = "1.0.0"

# =========================
# 7. Experiment Config
# =========================
if model_name == "cnn":
    experiment_name = "cnn"

elif model_name == "resnet" and use_pretrained:
    experiment_name = "resnet_pretrained"

else:
    experiment_name = "resnet"

# =========================
# 8. Time Config
# =========================
time_str = datetime.now().strftime(
    "%Y%m%d-%H%M%S"
)

# =========================
# 9. Path Config
# =========================
checkpoint_dir = "checkpoints"

output_dir = (
    f"outputs/{experiment_name}"
)

log_dir = (
    f"runs/{experiment_name}_{time_str}"
)

model_save_path = (
    f"{checkpoint_dir}/{experiment_name}.pth"
)

loss_curve_path = (
    f"{output_dir}/loss_curve.png"
)

acc_curve_path = (
    f"{output_dir}/accuracy_curve.png"
)

cm_path = (
    f"{output_dir}/confusion_matrix.png"
)

# =========================
# 10. Random Seed
# =========================
seed = 42

