import torch
import torch.nn as nn
from torchvision import models

class DeepfakeDetector(nn.Module):
    def __init__(self, hidden_size=256, num_layers=1, pretrained=True):
        """
        Deepfake Detector Architecture:
        1. CNN Backbone (ResNet18) to extract features from each face.
        2. LSTM to model temporal consistency across frames.
        3. Simple Linear Head for classification.
        """
        super(DeepfakeDetector, self).__init__()
        
        # 1. Spatial Feature Extractor (CNN)
        # Using ResNet18 because it's fast and effective for this scale
        resnet = models.resnet18(pretrained=pretrained)
        
        # Remvoe the last fully connected layer to get features
        # ResNet18's last layer is 'fc', and the layer before is 'avgpool'
        # We keep everything up to avgpool. 
        # Output shape of ResNet18 feature map is 512.
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_dim = 512
        
        # 2. Temporal Model (LSTM)
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # 3. Classifier Head
        # Projects LSTM output to a single probability score (Real vs Fake)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (Batch_Size, Sequence_Length, 3, 224, 224)
               representing a batch of video face sequences.
        Returns:
            probs: Tensor of shape (Batch_Size, Sequence_Length, 1)
                   Probability of each frame being FAKE (0=Real, 1=Fake).
        """
        batch_size, seq_len, c, h, w = x.size()
        
        # Flatten the batch and sequence dimensions for the CNN
        # CNN expects (N, C, H, W)
        x_reshaped = x.view(batch_size * seq_len, c, h, w)
        
        # Pass through CNN
        cnn_features = self.feature_extractor(x_reshaped) # Output: (B*S, 512, 1, 1)
        
        # Flatten features
        cnn_features = cnn_features.view(batch_size, seq_len, -1) # Output: (B, S, 512)
        
        # Pass through LSTM
        # lstm_out shape: (B, S, hidden_size)
        lstm_out, _ = self.lstm(cnn_features)
        
        # Pass through Classifier to get frame-level predictions
        probs = self.classifier(lstm_out) # Output: (B, S, 1)
        
        return probs

    def get_feature_vector(self, x):
        """Helper to get just the CNN features (for debugging/visualization)"""
        batch_size, seq_len, c, h, w = x.size()
        x_reshaped = x.view(batch_size * seq_len, c, h, w)
        features = self.feature_extractor(x_reshaped)
        return features.view(batch_size * seq_len, -1)
