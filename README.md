# CIFAR-10 Image Classification with CNN (PyTorch)

## 📌 Project Overview

This project builds a complete deep learning pipeline for image classification on the CIFAR-10 dataset using PyTorch.

Unlike a simple training script, this project focuses on:

* understanding training dynamics (underfitting vs overfitting)
* improving model performance through systematic optimization
* building a modular and reproducible training framework

The project simulates a real-world deep learning workflow, including debugging, tuning, evaluation, and visualization.

---

## 🧠 Model Architecture

**Input:** 3 × 32 × 32 RGB images

The model is a lightweight Convolutional Neural Network (CNN):

* Conv Block 1: 3 → 32
* Conv Block 2: 32 → 64
* Conv Block 3: 64 → 128
* Fully Connected Layers with Dropout
* Final classification into 10 classes

Each convolutional block consists of:

Conv → BatchNorm → ReLU → MaxPool

---

## ⚙️ Training Strategy

The training process incorporates multiple optimization techniques:

* **Loss Function:** CrossEntropyLoss
* **Optimizer:** SGD → Adam (for faster convergence)
* **Learning Rate Scheduler:** StepLR
* **Regularization:** Dropout
* **Early Stopping:** Prevent overfitting

### 📦 Data Augmentation

* RandomHorizontalFlip
* RandomCrop

---

## ⚙️ Training Details

* **Epochs:** 50
* **Batch Size:** 64
* **Learning Rate:** 0.001
* **Device:** GPU (if available)

---

## 📊 Results & Analysis

| Metric              | Value |
| ------------------- | ----- |
| Train Accuracy      | ~66%  |
| Validation Accuracy | ~73%  |
| Best Val Loss       | ~0.78 |

### 🔍 Observations

* Validation accuracy is higher than training accuracy, mainly due to:

  * Data augmentation applied only during training
  * Regularization effects such as Dropout

* Initial performance (~40%) was significantly improved through:

  * Optimizer change (SGD → Adam)
  * Learning rate tuning
  * Data augmentation

* The model shows stable convergence without severe overfitting.

---

## 📈 Visualization

Training and validation loss curves:

![Loss Curve](loss_curve.png)

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install torch torchvision matplotlib
```

### 2. Train the model

```bash
python train.py
```

---

## 📂 Project Structure

```
├── train.py          # Training pipeline
├── model.py          # CNN model definition
├── dataset.py        # Data loading & preprocessing
├── config.py         # Hyperparameter configuration
├── utils.py          # Helper functions
├── loss_curve.png    # Training visualization
├── best_model.pth    # Saved model
└── README.md
```

---

## 💡 Key Learnings

* Built a complete deep learning training pipeline from scratch
* Learned how to diagnose underfitting and overfitting
* Improved accuracy from ~40% to ~70%+ through systematic tuning
* Gained hands-on experience in model optimization and debugging

---

## 🔧 Future Work

* Replace CNN with ResNet for improved performance
* Apply advanced data augmentation (CutMix, MixUp)
* Extend the pipeline to medical image classification tasks

---

## 👤 Author

Ronglin Bai
Graduate Student in Artificial Intelligence
