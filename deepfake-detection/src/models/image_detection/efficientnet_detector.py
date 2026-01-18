import torch
import torch.nn as nn
from torchvision import models


class EfficientNetDetector(nn.Module):
    """EfficientNet-B0 backbone for binary classification."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
