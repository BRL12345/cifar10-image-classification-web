import torch
import matplotlib.pyplot as plt
import matplotlib
import os

from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from model import Mymodel
from config import *
from utils import save_model

matplotlib.use('Agg')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

#1、设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备" , device)

#2、CIFAR-10数据集
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),      # 随机翻转
    transforms.RandomCrop(32, padding=4),   # 随机裁剪（🔥关键）
    transforms.ToTensor(),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset=datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform_train
)

val_dataset=datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform_test
)

train_loader = DataLoader(train_dataset , batch_size = batch_size , shuffle=True)
val_loader = DataLoader(val_dataset , batch_size = batch_size , shuffle=False)

#4、模型，确保模型最后输出的是10类
model = Mymodel().to(device)

#5、损失函数&优化器
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

#6、记录指标
train_loss_list = []
val_loss_list = []
train_acc_list = []
val_acc_list = []

best_val_loss = float("inf")
patience = 5
counter = 0

#7、训练
for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")

    #------train-----
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for imgs ,labels , in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        outputs = model(imgs)
        loss = loss_fn(outputs , labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / max(len(train_loader),1)
    train_acc = correct / total

    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)

    #--------val--------
    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = loss_fn(outputs , labels)

            val_loss += loss.item()

            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total +=labels.size(0)

        val_loss = val_loss / max(len(val_loader),1)
        val_acc = correct / total

        val_loss_list.append(val_loss)
        val_acc_list.append(val_acc)

    #---------打印--------
    print(f"Train Loss: {train_loss:.4f} | "
          f"Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} | "
          f"Val Acc: {val_acc:.4f}")


    #-------early stopping-------
    if val_loss < best_val_loss :
        best_val_loss = val_loss
        counter = 0

        save_model(model, model_save_path)
        print(f"保存最优模型 val_loss:{val_loss:.4f}")

    else:
        counter +=1
        print(f"early stopping counter:{counter}/{patience}")
        if counter >= patience:
            print("early stopping triggered 停止训练")
            break
    scheduler.step()

# =========================
# 8、画图
# =========================
plt.plot(train_loss_list, label="Train Loss")
plt.plot(val_loss_list, label="Val Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Val Loss")

plt.legend()
plt.grid()

plt.savefig("loss_curve.png")
plt.show()











