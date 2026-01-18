import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.dataset import VideoDataset
from src.model import DeepfakeDetector
import argparse
import os
from tqdm import tqdm

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    # Check if data exists
    if args.use_images:
        from src.dataset_image import ImageDataset
        # For image training, we treat each image as a sample.
        # But our model expects (B, Seq_Len=1, C, H, W) or we modify model.
        # Actually our model forward takes (B, S, C, H, W).
        # We can simulate S=1.
        print("🚀 Training on Preprocessed Images (Fast Mode)")
        train_dataset = ImageDataset(root_dir=os.path.join(args.data_dir, "processed"), split='train')
    else:
        # Video Mode
        if not os.path.exists(args.data_dir):
            print(f"Data directory {args.data_dir} not found.")
            return

        # 1. Dataset & Loader
        train_dataset = VideoDataset(root_dir=args.data_dir, split='train', sequence_length=args.seq_len)
    
    # If dataset is empty, create dummy for code testing
    if len(train_dataset) == 0:
        print("Dataset is empty. Skipping training loop.")
        return

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0) # 0 workers for Win compatibility often
    
    # 2. Model
    model = DeepfakeDetector(hidden_size=256, num_layers=1).to(device)
    
    # 3. Loss & Optimizer
    criterion = nn.BCELoss() # Binary Cross Entropy
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 4. Training Loop
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for data, labels in pbar:
            data = data.to(device) 
            labels = labels.to(device) # (B, 1)
            
            # If using images, data is (B, C, H, W). Model needs (B, S, C, H, W)
            if data.ndim == 4:
                data = data.unsqueeze(1) # Add seq len of 1
            
            optimizer.zero_grad()
            
            # Forward
            # Model outputs frame-level probs: (B, S, 1)
            # We need video-level prediction for training usually, or we average
            probs = model(data) 
            
            # Average frame probabilities to get video probability
            video_probs = torch.mean(probs, dim=1) # (B, 1)
            
            loss = criterion(video_probs, labels)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix({"loss": running_loss / (pbar.n + 1)})
            
        print(f"Epoch {epoch+1} Request: Loss: {running_loss/len(train_loader):.4f}")
        
        # Save checkpoint
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), f"models/epoch_{epoch+1}.pth")
        
    print("Training complete. Model saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data", help="Path to data directory")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seq_len", type=int, default=10, help="Frames per clip")
    parser.add_argument("--use_images", action="store_true", help="Use preprocessed images instead of videos")
    args = parser.parse_args()
    
    train(args)
