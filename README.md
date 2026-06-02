# CIFAR10 Image Classification Web System

基于 PyTorch + FastAPI 的 CIFAR10 图像分类系统。

支持：

* CNN
* ResNet18
* FastAPI REST API
* HTML Web 页面
* Top-3 预测结果
* TensorBoard 可视化
* 模型信息展示
* 推理时间统计

---

# Project Structure

```text
CIRF-10/
│
├── models/
│   ├── cnn.py
│   └── resnet.py
│
├── templates/
│   └── index.html
│
├── checkpoints/
├── outputs/
├── runs/
├── assets/
│
├── train.py
├── infer.py
├── api.py
├── config.py
├── dataset.py
├── evaluate.py
├── logger.py
├── utils.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Features

* CIFAR10 图像分类
* CNN 模型训练
* ResNet18 模型训练
* 自动保存最佳模型
* TensorBoard 训练可视化
* 混淆矩阵评估
* Top-3 分类预测
* FastAPI 模型部署
* HTML Web 页面预测
* 模型信息展示
* 推理时间统计

---

# Training Pipeline

训练流程如下：

```text
Dataset
   ↓
DataLoader
   ↓
Model
   ↓
Train
   ↓
Validation
   ↓
Save Best Model
   ↓
TensorBoard
```

---

# Web Interface

项目主页：

![Homepage](assets/homepage.png)

---

# Prediction Result

支持 Top-3 分类预测：

![Prediction Result](assets/predict_result.png)

---

# Swagger API

FastAPI 自动生成 API 文档：

![Swagger](assets/swagger.png)

---

# TensorBoard

训练过程可视化：

![TensorBoard](assets/tensorboard.png)

---

# Confusion Matrix

模型评估结果：

![Confusion Matrix](assets/confusion_matrix.png)

---

# Environment

推荐环境：

```bash
Python 3.9
PyTorch
FastAPI
```

创建环境：

```bash
conda create -n py39 python=3.9
conda activate py39
```

安装依赖：

```bash
pip install -r requirements.txt
```

---

# Training

训练模型：

```bash
python train.py
```

训练完成后：

```text
checkpoints/
    best_model.pth
```

会自动生成最佳模型权重。

---

# Inference

单张图片预测：

```bash
python infer.py
```

预测结果示例：

```text
{
    "model": "resnet",
    "top3": [
        {
            "class": "dog",
            "confidence": 0.9933
        },
        {
            "class": "bird",
            "confidence": 0.0038
        },
        {
            "class": "cat",
            "confidence": 0.0028
        }
    ],
    "inference_time": 0.0147
}
```

---

# Run API

启动 FastAPI 服务：

```bash
uvicorn api:app --reload
```

打开浏览器：

```text
http://127.0.0.1:8000
```

---

# API Documentation

Swagger：

```text
http://127.0.0.1:8000/docs
```

ReDoc：

```text
http://127.0.0.1:8000/redoc
```

---

# Tech Stack

* Python
* PyTorch
* TorchVision
* FastAPI
* Jinja2
* TensorBoard
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Pillow

---

# Results

本项目实现了：

* 图像分类训练流程
* 模型评估流程
* 模型推理流程
* Web 部署流程

完成了从：

```text
Model Training
      ↓
Model Evaluation
      ↓
Model Inference
      ↓
FastAPI Deployment
      ↓
Web Application
```

的完整开发过程。

---

# Future Work

后续计划：

* YOLOv8 Object Detection
* Medical Image Segmentation
* UNet
* VM-UNet
* Vision Transformer (ViT)

---

# Author

Bai Ronglin

Artificial Intelligence Graduate Student

Research Interests:

* Medical Image Analysis
* Deep Learning
* AI for Healthcare
* Precision Nutrition
