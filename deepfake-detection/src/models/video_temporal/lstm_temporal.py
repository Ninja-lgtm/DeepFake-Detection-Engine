import torch
import torch.nn as nn


class LSTMTemporal(nn.Module):
    """Processes frame-level features with an LSTM head."""

    def __init__(self, input_dim: int = 512, hidden_dim: int = 256, num_layers: int = 2, num_classes: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, feat)
        output, _ = self.lstm(x)
        pooled = output[:, -1, :]
        return self.classifier(pooled)
