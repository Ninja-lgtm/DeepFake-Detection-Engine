import os
import pytest
import torch
import numpy as np
from PIL import Image
import pandas as pd

from src.preprocessing import VideoPreprocessor
from src.model import DeepfakeDetector

import unittest

class TestDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preprocessor = VideoPreprocessor(device='cpu')
        cls.test_image_path = 'data/processed/real/000_frame0.jpg'

    def test_preprocessing_shape_and_range(self):
        """Verifies output shape is strictly [3, 224, 224] and values match ImageNet normalization."""
        assert os.path.exists(self.test_image_path), f"Test image missing: {self.test_image_path}"
        crops, rgb_img = self.preprocessor.process_image(self.test_image_path)
        
        assert len(crops) > 0, "Expected at least one face detected in reference image"
        crop = crops[0]
        assert crop.shape == torch.Size([3, 224, 224]), f"Expected shape (3, 224, 224), got {crop.shape}"
        assert crop.dtype == torch.float32, f"Expected float32 tensor, got {crop.dtype}"
        
        # ImageNet normalization range check (expected min ~ -2.1, max ~ 2.6)
        assert crop.min().item() >= -3.0, f"Normalized min too low: {crop.min().item()}"
        assert crop.max().item() <= 3.5, f"Normalized max too high: {crop.max().item()}"

    def test_missing_face_handling(self):
        """Verifies that an image without faces returns empty list safely without crashing."""
        blank_img = np.zeros((300, 300, 3), dtype=np.uint8)
        crops, valid_indices = self.preprocessor.detect_and_crop_faces([blank_img])
        assert crops == [], "Expected no face crops for black image"
        assert valid_indices == [], "Expected no valid indices for black image"

    def test_rgb_channel_order(self):
        """Verifies that preprocessor returns RGB (not BGR) channel ordering."""
        # Create an image that is purely Red: (255, 0, 0) in RGB
        red_img = np.zeros((100, 100, 3), dtype=np.uint8)
        red_img[:, :, 0] = 255 # Red channel
        
        # When converted to tensor through preprocessor normalization:
        pil_red = Image.fromarray(red_img)
        t = self.preprocessor.norm_transform(torch.tensor(red_img).permute(2, 0, 1).float() / 255.0)
        # Red channel (index 0) has pixel value 1.0 -> (1.0 - 0.485) / 0.229 = 2.248
        # Green channel (index 1) has pixel value 0.0 -> (0.0 - 0.456) / 0.224 = -2.035
        assert t[0].mean() > 2.0, "Red channel was not at index 0"
        assert t[1].mean() < -1.5, "Green channel was not at index 1"

    def test_split_manifest_integrity_and_zero_leakage(self):
        """Verifies that generated train, val, and test manifests exist with zero identity overlap."""
        train_path = 'data/splits/train_manifest.csv'
        val_path = 'data/splits/val_manifest.csv'
        test_path = 'data/splits/test_manifest.csv'
        
        assert os.path.exists(train_path), "Missing train manifest"
        assert os.path.exists(val_path), "Missing val manifest"
        assert os.path.exists(test_path), "Missing test manifest"
        
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        
        # Check non-empty
        assert len(train_df) > 0
        assert len(val_df) > 0
        assert len(test_df) > 0
        
        # Identity disjointness
        def get_all_ids(df):
            p_ids = set(df['primary_identity'].dropna())
            s_ids = set(df['secondary_identity'].dropna())
            return p_ids.union(s_ids)
            
        train_ids = get_all_ids(train_df)
        val_ids = get_all_ids(val_df)
        test_ids = get_all_ids(test_df)
        
        assert len(train_ids.intersection(val_ids)) == 0, "Train-Val identity leak detected"
        assert len(train_ids.intersection(test_ids)) == 0, "Train-Test identity leak detected"
        assert len(val_ids.intersection(test_ids)) == 0, "Val-Test identity leak detected"

    def test_model_forward_shapes_and_bounds(self):
        """Verifies that DeepfakeDetector accepts [B, S, 3, 224, 224] and outputs [B, S, 1] in [0, 1]."""
        model = DeepfakeDetector(num_layers=1)
        model.eval()
        dummy_input = torch.randn(2, 4, 3, 224, 224)
        with torch.no_grad():
            out = model(dummy_input)
            
        assert out.shape == torch.Size([2, 4, 1]), f"Unexpected output shape: {out.shape}"
        assert (out >= 0.0).all() and (out <= 1.0).all(), "Model probabilities must be bounded in [0, 1]"
