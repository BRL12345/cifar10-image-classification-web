import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import random
import numpy as np

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import get_model
from config import *
from utils import save_model, plot_confusion_matrix, compute_per_class_accuracy

# =========================
# 创建目录
# =========================
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# =========================
# 固定随机种子
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(seed)

# =========================
# 设备
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)

# =========================
# 数据
# =========================
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),
                         (0.2023,0.1994,0.2010))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),
                         (0.2023,0.1994,0.2010))
])

train_dataset = datasets.CIFAR10("./data", train=True, download=True, transform=transform_train)
val_dataset = datasets.CIFAR10("./data", train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# =========================
# 模型
# =========================
model = get_model(model_name).to(device)
print("当前模型:", model_name)

# =========================
# 优化器
# =========================
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

# =========================
# 训练
# =========================
best_val_loss = float("inf")
counter = 0

train_loss_list, val_loss_list = [], []
train_acc_list, val_acc_list = [], []

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")

    model.train()
    total_loss, correct, total = 0, 0, 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        outputs = model(imgs)
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / len(train_loader)
    train_acc = correct / total

    model.eval()
    val_loss, correct, total = 0, 0, 0

    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            outputs = model(imgs)
            loss = loss_fn(outputs, labels)

            val_loss += loss.item()

            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)
    val_acc = correct / total

    train_loss_list.append(train_loss)
    val_loss_list.append(val_loss)
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)

    print(f"Train Loss: {train_loss:.4f} | " 
          f"Train Acc: {train_acc:.4f} | " 
          f"Val Loss: {val_loss:.4f} | " 
          f"Val Acc: {val_acc:.4f}")

    # early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
        save_model(model, model_save_path)
        print("保存最优模型")
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping")
            break

    scheduler.step()

# =========================
# 画图
# =========================
plt.plot(train_loss_list, label="Train")
plt.plot(val_loss_list, label="Val")
plt.legend()
plt.savefig(loss_curve_path)
plt.close()

plt.plot(train_acc_list, label="Train")
plt.plot(val_acc_list, label="Val")
plt.legend()
plt.savefig(acc_curve_path)
plt.close()

# =========================
# 混淆矩阵（🔥用最优模型）
# =========================
model.load_state_dict(torch.load(model_save_path))
model.eval()

all_preds, all_labels = [], []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        preds = outputs.argmax(1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

classes = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']

cm = plot_confusion_matrix(all_labels, all_preds, classes, cm_path)

acc_dict = compute_per_class_accuracy(cm, classes)

print("\nPer-class Accuracy:")
for k,v in acc_dict.items():
    print(k, f"{v:.4f}")