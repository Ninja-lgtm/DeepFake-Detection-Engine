import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from src.dataset import VideoDataset
from src.model import DeepfakeDetector
import argparse
import os
import random

def train_overfit():
    print("🧪 STARTING OVERFIT TEST")
    print("Goal: Loss must go to 0.000. If not, the code is broken.")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 1. Load Dataset but take only 2 items (1 real, 1 fake if possible)
    full_dataset = VideoDataset(root_dir="data", split='train', sequence_length=10)
    
    # Filter to get 1 real and 1 fake
    real_indices = [i for i, x in enumerate(full_dataset.all_videos) if x[1] == 0.0]
    fake_indices = [i for i, x in enumerate(full_dataset.all_videos) if x[1] == 1.0]
    
    if not real_indices or not fake_indices:
        print("❌ Data error: Need at least 1 real and 1 fake video.")
        return

    # Take 1 of each
    subset_indices = [real_indices[0], fake_indices[0]] 
    small_dataset = Subset(full_dataset, subset_indices)
    
    print(f"Selected {len(small_dataset)} items for overfitting.")
    
    train_loader = DataLoader(small_dataset, batch_size=2, shuffle=True)
    
    # 2. Model
    model = DeepfakeDetector(hidden_size=256, num_layers=1).to(device)
    model.train()
    
    # 3. Aggressive Optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001) # constant LR
    
    # 4. Loop
    for epoch in range(20):
        total_loss = 0
        for videos, labels in train_loader:
            videos, labels = videos.to(device), labels.to(device)
            
            optimizer.zero_grad()
            probs = model(videos)
            video_probs = torch.mean(probs, dim=1)
            
            loss = criterion(video_probs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/20 | Loss: {total_loss:.6f}")
        
    print("✅ Test Complete. If Loss < 0.01, the CODE IS GOOD.")

if __name__ == "__main__":
    train_overfit()
