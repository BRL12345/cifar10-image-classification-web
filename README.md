# CIFAR-10 Image Classification: CNN vs ResNet (PyTorch)

## 📌 Project Overview

This project builds a complete deep learning pipeline for image classification on the CIFAR-10 dataset using PyTorch.
It focuses on comparing a custom Convolutional Neural Network (CNN) with a ResNet-18 model to analyze the impact of network depth and residual connections.

---

## 🎯 Objectives

* Implement a full training pipeline (data loading, training, evaluation, visualization)
* Compare CNN and ResNet performance on CIFAR-10
* Analyze training behavior using loss curves, accuracy curves, and confusion matrices
* Understand the effect of residual connections (skip connections)

---

## 🧠 Models

### 1️⃣ Custom CNN

* 3 convolution blocks (Conv + BN + ReLU + Pooling)
* Fully connected classifier
* Lightweight baseline model

### 2️⃣ ResNet-18

* Standard ResNet architecture
* Uses residual (skip) connections
* Deeper network with stronger feature extraction ability

---

## ⚙️ Training Setup

* Dataset: CIFAR-10
* Optimizer: Adam
* Learning rate: 0.001
* Batch size: 64
* Epochs: 30
* Scheduler: StepLR (step=10, gamma=0.5)
* Data augmentation:

  * RandomCrop
  * RandomHorizontalFlip
* Normalization: CIFAR-10 mean & std
* Early Stopping: patience = 5

---

## 📊 Results

### 🔹 CNN

* Validation Accuracy: **~82%–83%**
* Training is stable and converges well
* No obvious overfitting
* Slight confusion between similar classes (cat vs dog, bird vs airplane)

---

### 🔹 ResNet-18

* Validation Accuracy: **~85%–88%**
* Faster convergence than CNN
* Higher final accuracy
* Better performance on difficult classes

---

## 📈 Training Analysis

### Accuracy Curve

* CNN: Gradual improvement, stable convergence
* ResNet: Faster convergence and smoother curve

### Loss Curve

* CNN: Steady decrease, slight fluctuation in later stage
* ResNet: Faster loss reduction and better optimization

---

## 🔍 Confusion Matrix Analysis

### CNN

* Good performance on:

  * automobile, ship, truck
* Common confusion:

  * cat vs dog
  * bird vs airplane

### ResNet

* Improved classification across most classes
* Reduced confusion in:

  * bird vs airplane
  * deer vs horse
* Still slight confusion in:

  * cat vs dog (fine-grained features)

---

## 🚀 Key Findings

* ResNet significantly outperforms CNN in both accuracy and convergence speed
* Residual connections help training deeper networks effectively
* Training strategy (data augmentation, normalization, scheduler) greatly impacts performance
* Confusion matrix reveals class-level weaknesses beyond overall accuracy

---

## 📁 Project Structure

```
CIFAR10-Project/
│── train.py
│── model.py
│── config.py
│── utils.py
│── outputs/
│   ├── cnn/
│   └── resnet/
│── checkpoints/
```

---

## 💡 Future Work

* Try deeper models (ResNet34, ResNet50)
* Add pretrained weights
* Use advanced augmentation (CutMix, MixUp)
* Hyperparameter tuning
* Deploy model (Flask / FastAPI)

---

## 🎤 Interview Highlights

* Built a full deep learning training pipeline from scratch
* Compared CNN vs ResNet with quantitative and visual analysis
* Improved model performance from ~70% → ~85%+
* Demonstrated understanding of residual learning and generalization

---

## 🛠 Tech Stack

* Python
* PyTorch
* torchvision
* matplotlib
* numpy

---

## 📬 Author

Ronglin Bai
(Master Student in Artificial Intelligence)

---
