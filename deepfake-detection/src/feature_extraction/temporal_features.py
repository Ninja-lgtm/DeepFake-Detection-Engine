import torch
import torch.nn as nn


class TemporalFeatureExtractor(nn.Module):
    """Temporal pooling over frame embeddings."""

    def __init__(self, mode: str = "mean"):
        super().__init__()
        if mode not in {"mean", "max"}:
            raise ValueError("mode must be 'mean' or 'max'")
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, feat)
        if self.mode == "mean":
            return x.mean(dim=1)
        return x.max(dim=1).values
