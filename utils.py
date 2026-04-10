import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def save_model(model, path):
    torch.save(model.state_dict(), path)


def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=classes,
                yticklabels=classes)

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")

    plt.savefig(save_path)
    plt.close()

    return cm


def compute_per_class_accuracy(cm, classes):
    acc_dict = {}
    for i, cls in enumerate(classes):
        total = cm[i].sum()
        acc = cm[i][i] / total if total != 0 else 0
        acc_dict[cls] = acc
    return acc_dict