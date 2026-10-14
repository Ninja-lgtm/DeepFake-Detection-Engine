import torch
import cv2
import json
import argparse
import os
import numpy as np
from src.preprocessing import VideoPreprocessor
from src.model import DeepfakeDetector

class InferencePipeline:
    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device)
        self.preprocessor = VideoPreprocessor(device=device)
        # Architecture must match training (num_layers=1 used in train.py)
        self.model = DeepfakeDetector(num_layers=1).to(self.device)
        
        if model_path and os.path.exists(model_path):
            print(f"Loading model weights from {model_path}...")
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            print("WARNING: No model weights found! Using random initialization (Predictions will be random).")
            # For hackathon: If no weights, maybe use a dummy heuristic or just warn?
            # We will proceed for checking pipeline code.

        self.model.eval()

    def process_video(self, video_path, threshold=0.5, aggregation='mean'):
        """
        Full pipeline: Video -> Frames -> Faces -> Model -> Timestamps
        """
        print(f"Processing video: {video_path}")
        
        # 1. Extraction
        frames, timestamps = self.preprocessor.extract_frames(video_path, frame_rate=5) # 5 FPS for speed
        if not frames:
            return {"error": "No frames extracted or video corrupted"}
        
        # 2. Face Detection
        face_crops, valid_indices = self.preprocessor.detect_and_crop_faces(frames)
        
        if not face_crops:
             return {
                "input_type": "video",
                "status": "no_face",
                "video_is_fake": False,
                "overall_confidence": 0.0,
                "manipulated_segments": [],
                "note": "No faces detected in video. Unable to analyze."
            }
            
        # 3. Model Inference
        # Prepare tensor: (1, Seq_Len, 3, 224, 224)
        # Note: MTCNN output is tensor, usually roughly normalized but may need standardization
        # We stack them.
        faces_tensor = torch.stack(face_crops).to(self.device)
        
        # Add batch dimension
        faces_tensor = faces_tensor.unsqueeze(0) 
        
        with torch.no_grad():
            # Output: (1, Seq_Len, 1)
            probs = self.model(faces_tensor)
            
        probs = probs.squeeze().cpu().numpy() # Array of probabilities per detected face frame
        
        # Handle single frame case
        if probs.ndim == 0:
            probs = np.array([probs])
            
        # 4. Localization Logic
        # Map back to original timestamps using valid_indices
        valid_timestamps = [timestamps[i] for i in valid_indices]
        
        # Identify manipulation
        # Use dynamic threshold
        is_fake_frame = probs > threshold
        
        manipulated_segments = []
        start_time = None
        current_confidences = []
        
        for i, (fake, time, conf) in enumerate(zip(is_fake_frame, valid_timestamps, probs)):
            if fake:
                if start_time is None:
                    start_time = time
                current_confidences.append(conf)
            else:
                if start_time is not None:
                    # End of a segment
                    end_time = valid_timestamps[i-1] # previous frame was the last fake one
                    seg_conf = float(np.mean(current_confidences))
                    manipulated_segments.append({
                        "start_time": f"{start_time:.2f}",
                        "end_time": f"{end_time:.2f}",
                        "confidence": seg_conf
                    })
                    start_time = None
                    current_confidences = []
        
        # Check if segment extends to the end
        if start_time is not None:
             end_time = valid_timestamps[-1]
             seg_conf = float(np.mean(current_confidences))
             manipulated_segments.append({
                        "start_time": f"{start_time:.2f}",
                        "end_time": f"{end_time:.2f}",
                        "confidence": seg_conf
             })

        # Overall decision using configurable aggregation rule
        if aggregation == 'mean':
            video_conf = float(np.mean(probs)) if len(probs) > 0 else 0.0
        elif aggregation == 'top_k':
            k = max(1, int(0.20 * len(probs)))
            video_conf = float(np.mean(np.sort(probs)[-k:])) if len(probs) > 0 else 0.0
        elif aggregation == 'trimmed_mean':
            if len(probs) >= 10:
                p_sorted = np.sort(probs)
                trim = max(1, int(0.05 * len(probs)))
                video_conf = float(np.mean(p_sorted[trim:len(probs)-trim]))
            else:
                video_conf = float(np.mean(probs)) if len(probs) > 0 else 0.0
        else: # 'max'
            video_conf = float(np.max(probs)) if len(probs) > 0 else 0.0

        video_is_fake = bool(video_conf > threshold)
        
        result = {
            "input_type": "video",
            "video_is_fake": video_is_fake,
            "overall_confidence": video_conf,
            "max_confidence": float(np.max(probs)) if len(probs) > 0 else 0.0,
            "mean_confidence": float(np.mean(probs)) if len(probs) > 0 else 0.0,
            "aggregation_method": aggregation,
            "manipulated_segments": manipulated_segments
        }
        
        return result

    def process_input_image(self, image_path, threshold=0.5):
        """
        Process a single image.
        """
        # 1. Processing
        face_crops, image_rgb = self.preprocessor.process_image(image_path)
        
        if not face_crops:
             return {
                "input_type": "image",
                "status": "no_face",
                "is_fake": False,
                "confidence": 0.0,
                "note": "No faces detected in image. Unable to analyze."
            }
            
        # 2. Inference
        # Stack crops (usually just 1)
        faces_tensor = torch.stack(face_crops).to(self.device)
        
        # Add batch and sequence dim: (1, 1, 3, 224, 224)
        faces_tensor = faces_tensor.unsqueeze(0) 
        
        with torch.no_grad():
            # Output: (1, 1, 1)
            probs = self.model(faces_tensor)
            
        prob = float(probs.item())
        is_fake = prob > threshold
        
        return {
            "input_type": "image",
            "is_fake": is_fake,
            "confidence": prob
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default=None, help="Path to trained model weights")
    args = parser.parse_args()
    
    pipeline = InferencePipeline(model_path=args.model)
    result = pipeline.process_video(args.video)
    
    print(json.dumps(result, indent=2))
    
    # Save to file
    output_path = os.path.join("outputs", "result.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Result saved to {output_path}")
