import torch
import tempfile
from pathlib import Path

import pytest

from src.utils.metrics import compute_accuracy, compute_auc
from src.utils.checkpoint import save_checkpoint, load_checkpoint


class TestMetrics:
    def test_accuracy_perfect(self):
        logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        labels = torch.tensor([1, 0])
        acc = compute_accuracy(logits, labels)
        assert acc == 1.0

    def test_accuracy_zero(self):
        logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        labels = torch.tensor([0, 1])
        acc = compute_accuracy(logits, labels)
        assert acc == 0.0

    def test_auc_perfect(self):
        logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        labels = torch.tensor([1, 0])
        auc = compute_auc(logits, labels)
        assert auc == 1.0


class TestCheckpoint:
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.pth"
            state = {"epoch": 5, "value": 42}
            save_checkpoint(state, str(path))
            loaded = load_checkpoint(str(path))
            assert loaded == state
