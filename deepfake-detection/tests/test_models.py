import torch
import pytest

from src.models.image_detection import CNNSimpleDetector, EfficientNetDetector, EnsembleDetector
from src.models.video_temporal import LSTMTemporal, TransformerTemporal


class TestImageDetectors:
    def test_cnn_detector_output_shape(self):
        model = CNNSimpleDetector(num_classes=2)
        x = torch.randn(4, 3, 224, 224)
        out = model(x)
        assert out.shape == (4, 2)

    def test_efficientnet_detector_output_shape(self):
        model = EfficientNetDetector(num_classes=2)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 2)

    def test_ensemble_detector_output_shape(self):
        m1 = CNNSimpleDetector(num_classes=2)
        m2 = CNNSimpleDetector(num_classes=2)
        ensemble = EnsembleDetector([m1, m2])
        x = torch.randn(2, 3, 224, 224)
        out = ensemble(x)
        assert out.shape == (2, 2)


class TestVideoModels:
    def test_lstm_temporal_output(self):
        model = LSTMTemporal(input_dim=512, hidden_dim=128, num_layers=1, num_classes=2)
        x = torch.randn(2, 16, 512)
        out = model(x)
        assert out.shape == (2, 2)

    def test_transformer_temporal_output(self):
        model = TransformerTemporal(input_dim=512, hidden_dim=128, num_layers=2, num_heads=4, num_classes=2)
        x = torch.randn(2, 16, 512)
        out = model(x)
        assert out.shape == (2, 2)
