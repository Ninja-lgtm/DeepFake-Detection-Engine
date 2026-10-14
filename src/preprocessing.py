import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image
from torchvision import transforms

class VideoPreprocessor:
    def __init__(self, device='cpu'):
        """
        Standardized preprocessor for training, validation, evaluation, and inference.
        Guarantees:
        - Strict 224x224 RGB crop output
        - Consistent ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        - Graceful handling of missing faces
        """
        self.device = device
        # MTCNN configured to crop directly to 224x224 with 20px contextual margin
        self.mtcnn = MTCNN(
            image_size=224,
            margin=20,
            keep_all=False,
            select_largest=True,
            post_process=False,
            device=self.device
        )
        self.norm_transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def normalize_crop(self, crop_tensor):
        """
        Applies ImageNet normalization to a (3, 224, 224) uint8/float tensor [0, 255].
        """
        if crop_tensor is None:
            return None
        float_tensor = crop_tensor.float() / 255.0
        return self.norm_transform(float_tensor)

    def extract_frames(self, video_path, frame_rate=5):
        """
        Extract frames from a video at a specific frame rate.
        Returns:
            frames (list): List of frame images (numpy arrays in RGB).
            timestamps (list): List of timestamps (in seconds) for each frame.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps / frame_rate) if (fps and fps > frame_rate) else 1
        
        frames = []
        timestamps = []
        
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if count % frame_interval == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                
                # Calculate timestamp
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                timestamps.append(timestamp)
            
            count += 1
            
        cap.release()
        return frames, timestamps

    def detect_and_crop_faces(self, frames):
        """
        Detects faces in a list of frames, crops them to 224x224, and normalizes them with ImageNet stats.
        Returns:
            face_crops (list): List of normalized face tensors [3, 224, 224].
            valid_indices (list): Indices of frames where a face was found.
        """
        face_crops = []
        valid_indices = []
        
        for i, frame in enumerate(frames):
            if isinstance(frame, np.ndarray):
                frame_pil = Image.fromarray(frame)
            else:
                frame_pil = frame
            
            # mtcnn returns [3, 224, 224] tensor in [0, 255] because post_process=False
            crop = self.mtcnn(frame_pil)
            
            if crop is not None:
                norm_crop = self.normalize_crop(crop)
                face_crops.append(norm_crop)
                valid_indices.append(i)
                
        return face_crops, valid_indices

    def process_image(self, image_path):
        """
        Reads a single image and detects faces.
        Returns:
            face_crops (list): List of normalized face tensors [3, 224, 224].
            image (numpy array): Original image in RGB.
        """
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(frame_rgb)
        
        crop = self.mtcnn(frame_pil)
        face_crops = []
        if crop is not None:
            norm_crop = self.normalize_crop(crop)
            face_crops.append(norm_crop)
             
        return face_crops, frame_rgb
