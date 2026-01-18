import torch
from torch.utils.data import Dataset
import os
import glob
import random
from PIL import Image
import torchvision.transforms as transforms

class ImageDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir (str): Path to processed data (e.g., 'data/processed')
            split (str): Ignored for now as we just have 'real'/'fake' folders
                         We can do random split in training loop.
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Load file paths
        # If split is 'train', we might take first 80%.
        # But for simplicity, let's load ALL and let DataLoader shuffle.
        
        self.real_images = glob.glob(os.path.join(root_dir, 'real', '*.jpg'))
        self.fake_images = glob.glob(os.path.join(root_dir, 'fake', '*.jpg'))
        
        # Combine
        self.all_files = [(x, 0.0) for x in self.real_images] + [(x, 1.0) for x in self.fake_images]
        random.shuffle(self.all_files)
        
        print(f"Dataset Loaded: {len(self.real_images)} Real, {len(self.fake_images)} Fake images.")
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, idx):
        img_path, label = self.all_files[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            
            # Label needs to be float for BCELoss
            return image, torch.tensor([label], dtype=torch.float32)
            
        except Exception as e:
            return torch.zeros(3, 224, 224), torch.tensor([label], dtype=torch.float32)

# Wrapper to mimic VideoDataset interface so we don't break existing code if possible
# Or we just update train.py
