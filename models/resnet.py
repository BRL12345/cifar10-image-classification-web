# models/resnet.py

import torch.nn as nn
from config import num_classes
from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


# =========================
# ResNet18 Model
# =========================
class ResNetModel(nn.Module):

    def __init__(
            self,
            num_classes=num_classes,
            use_pretrained=True
    ):
        super().__init__()

        # =========================
        # Load Pretrained Weights
        # =========================
        if use_pretrained:

            weights = (
                ResNet18_Weights.IMAGENET1K_V1
            )

        else:

            weights = None

        # =========================
        # Load Backbone
        # =========================
        self.backbone = resnet18(
            weights=weights
        )

        # =========================
        # Replace Classifier
        # =========================
        in_features = (
            self.backbone.fc.in_features
        )

        self.backbone.fc = nn.Linear(
            in_features,
            num_classes
        )

    # =========================
    # Forward
    # =========================
    def forward(self, x):

        x = self.backbone(x)

        return x