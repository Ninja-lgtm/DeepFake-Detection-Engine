import torch
import torch.nn as nn
from torchvision import models


class SpatialFeatureExtractor(nn.Module):
    """CNN backbone that outputs spatial embeddings."""

    def __init__(self, backbone: str = "resnet18", output_dim: int = 512):
        super().__init__()
        if backbone == "resnet18":
            model = models.resnet18(weights=None)
            layers = list(model.children())[:-1]
            self.encoder = nn.Sequential(*layers)
            self.out_dim = model.fc.in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.proj = nn.Linear(self.out_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        feats = feats.flatten(1)
        return self.proj(feats)
