from typing import Tuple

import torch
from sklearn import metrics


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == labels).sum().item()
    return correct / labels.numel()


def compute_auc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    probs = logits.softmax(dim=1)[:, 1].detach().cpu().numpy()
    y_true = labels.detach().cpu().numpy()
    try:
        return metrics.roc_auc_score(y_true, probs)
    except ValueError:
        return 0.0
