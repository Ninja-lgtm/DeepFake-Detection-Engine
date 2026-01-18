import torch
import torch.nn as nn

from .attention_modules import TemporalSelfAttention


class TransformerTemporal(nn.Module):
    """Transformer encoder over frame-level embeddings."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        num_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [TemporalSelfAttention(dim=hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, feat)
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        pooled = x.mean(dim=1)
        return self.classifier(pooled)
