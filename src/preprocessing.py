import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image

class VideoPreprocessor:
    def __init__(self, device='cpu'):
        """
        Initialize the preprocessor with MTCNN for face detection.
        """
        self.device = device
        # MTCNN is a standard, robust face detector
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.device)

    def extract_frames(self, video_path, frame_rate=5):
        """
        Extract frames from a video at a specific frame rate.
        Returns:
            frames (list): List of frame images (numpy arrays).
            timestamps (list): List of timestamps (in seconds) for each frame.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps / frame_rate) if fps > frame_rate else 1
        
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
        Detects faces in a list of frames and crops them.
        Returns:
            face_crops (list): List of face tensors/images.
            valid_indices (list): Indices of frames where a face was found.
        """
        face_crops = []
        valid_indices = []
        
        print(f"Detecting faces in {len(frames)} frames...")
        
        # Batch processing not supported by vanilla MTCNN call easily on list of numpy, 
        # so we iterate. For speed, can batch later if needed.
        for i, frame in enumerate(frames):
            frame_pil = Image.fromarray(frame)
            
            # mtcnn returns a cropped tensor if return_prob=False (default)
            # save_path=None means it returns the tensor
            face_tensor = self.mtcnn(frame_pil)
            
            if face_tensor is not None:
                face_crops.append(face_tensor)
                valid_indices.append(i)
            else:
                # If no face found, we might skip this frame or use full frame (bad idea for deepfake)
                # For now, skip.
                pass
                
        return face_crops, valid_indices

    def process_image(self, image_path):
        """
        Reads a single image and detects faces.
        Returns:
            face_crops (list): List of face tensors.
            image (numpy array): Original image in RGB.
        """
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(frame_rgb)
        
        # Detect faces
        face_tensor = self.mtcnn(frame_pil)
        
        face_crops = []
        if face_tensor is not None:
             # MTCNN returns a list of tensors if multiple faces, or single tensor?
             # If keep_all=False (default in __init__), it returns a single tensor [3, H, W]
             # or None.
             # Actually, if we want to detect ALL faces in an image, we should probably set keep_all=True for images.
             # But our init says keep_all=False. Let's stick to single biggest face for now to avoid re-init cost.
             face_crops.append(face_tensor)
             
        return face_crops, frame_rgb

if __name__ == "__main__":
    # Test code
    processor = VideoPreprocessor()
    # print("Ready to process.")
