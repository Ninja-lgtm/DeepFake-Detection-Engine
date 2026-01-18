import torch
from torch.utils.data import Dataset
import os
import glob
import random
from src.preprocessing import VideoPreprocessor

class VideoDataset(Dataset):
    def __init__(self, root_dir, split='train', sequence_length=20, transform=None):
        """
        Args:
            root_dir (str): Path to dataset (e.g., 'data/'). Expected structure:
                            data/train/real, data/train/fake
            split (str): 'train' or 'val'
            sequence_length (int): Number of frames to sample per video clip.
        """
        self.root_dir = root_dir
        self.split = split
        self.sequence_length = sequence_length
        self.transform = transform
        
        self.preprocessor = VideoPreprocessor()
        
        # Load file paths
        self.real_videos = glob.glob(os.path.join(root_dir, split, 'real', '*.mp4'))
        self.fake_videos = glob.glob(os.path.join(root_dir, split, 'fake', '*.mp4'))
        
        self.all_videos = [(v, 0.0) for v in self.real_videos] + [(v, 1.0) for v in self.fake_videos]
        random.shuffle(self.all_videos)
        
        print(f"Found {len(self.real_videos)} Real and {len(self.fake_videos)} Fake videos in {split} set.")

    def __len__(self):
        return len(self.all_videos)

    def __getitem__(self, idx):
        video_path, label = self.all_videos[idx]
        
        try:
            # On-the-fly preprocessing (slow but simple for code demo)
            # In production, you would pre-calculate these and save to disk
            frames, _ = self.preprocessor.extract_frames(video_path, frame_rate=5)
            face_crops, _ = self.preprocessor.detect_and_crop_faces(frames)
            
            if len(face_crops) < self.sequence_length:
                # If video is too short, pad with the last frame
                if len(face_crops) == 0:
                    # Handle empty case (no face found) - Return explicit zero tensors or skip
                    # For simplicity, returning random noise to prevent crash, but label is 0
                    # ideally we skip this item in collate_fn
                    return torch.zeros(self.sequence_length, 3, 224, 224), torch.tensor([label])
                
                padding = [face_crops[-1]] * (self.sequence_length - len(face_crops))
                face_crops.extend(padding)
            else:
                # Random crop or center crop of the sequence
                # Simple: take first N frames or random start
                start_idx = random.randint(0, len(face_crops) - self.sequence_length)
                face_crops = face_crops[start_idx : start_idx + self.sequence_length]
            
            # Stack into tensor: (Seq_Len, 3, 224, 224)
            data = torch.stack(face_crops)
            
            # Note: MTCNN output is normalized 0-1 or 0-255? 
            # facenet-pytorch mtcnn returns normalized tensors if post_process=True (default true)
            
            return data, torch.tensor([label], dtype=torch.float32)
            
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
            # Return dummy
            return torch.zeros(self.sequence_length, 3, 224, 224), torch.tensor([label], dtype=torch.float32)
