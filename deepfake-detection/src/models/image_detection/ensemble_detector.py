import torch
import torch.nn as nn


class EnsembleDetector(nn.Module):
    """Simple logits averaging ensemble."""

    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = [m(x) for m in self.models]
        return torch.stack(logits, dim=0).mean(dim=0)
