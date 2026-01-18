import pytest
import tempfile
from pathlib import Path

from src.data_processing.augmentation import build_image_transforms, build_video_transforms


class TestAugmentations:
    def test_image_transforms_callable(self):
        transform = build_image_transforms(image_size=224)
        assert callable(transform)

    def test_video_transforms_callable(self):
        transform = build_video_transforms(image_size=224)
        assert callable(transform)
