import os
import cv2
import glob
import torch
import argparse
from tqdm import tqdm
from facenet_pytorch import MTCNN
from PIL import Image

def preprocess_full_dataset(source_root, output_root):
    """
    Crawls the entire source folder for .mp4 files.
    Extracts faces.
    Saves them to:
      output_root/train/real/
      output_root/train/fake/
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    mtcnn = MTCNN(keep_all=False, select_largest=True, device=device, post_process=False)
    
    # 1. Scan for all videos
    print(f"Scanning {source_root} ...")
    all_videos = glob.glob(os.path.join(source_root, "**", "*.mp4"), recursive=True)
    print(f"Found {len(all_videos)} total videos.")
    
    # 2. Sort into Real vs Fake
    real_videos = [v for v in all_videos if "original" in v.lower() or "youtube" in v.lower()]
    fake_videos = [v for v in all_videos if "manipulated" in v.lower() or "deepfakes" in v.lower()]
    
    print(f"Identifying: {len(real_videos)} Real, {len(fake_videos)} Fake.")
    
    # Create Output Dirs
    os.makedirs(os.path.join(output_root, "processed", "real"), exist_ok=True)
    os.makedirs(os.path.join(output_root, "processed", "fake"), exist_ok=True)
    
    # 3. Processing Function
    def process_list(video_list, label_name):
        count = 0
        for vid_path in tqdm(video_list, desc=f"Processing {label_name}"):
            vid_base = os.path.splitext(os.path.basename(vid_path))[0]
            
            cap = cv2.VideoCapture(vid_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Heuristic: Take 10 frames evenly spaced per video to save space/time
            # For 7000 videos * 10 frames = 70,000 images (Manageable)
            indices = [int(i * frame_count / 10) for i in range(10)]
            
            for f_idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frame = cap.read()
                if not ret: continue
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                # Detect Face
                try:
                    # save_path=None returns tensor. 
                    # We want to save the image directly if possible or convert tensor back.
                    # Actually MTCNN has save_path argument but it processes one by one.
                    # easier: get box, crop manually using opencv (faster than PIL)
                    boxes, _ = mtcnn.detect(frame_pil)
                    
                    if boxes is not None:
                        # Take largest box
                        box = boxes[0] 
                        x1, y1, x2, y2 = [int(b) for b in box]
                        
                        # Pad slightly
                        h, w, _ = frame.shape
                        x1 = max(0, x1 - 10)
                        y1 = max(0, y1 - 10)
                        x2 = min(w, x2 + 10)
                        y2 = min(h, y2 + 10)
                        
                        face_img = frame[y1:y2, x1:x2] # BGR is fine for imwrite
                        
                        save_name = f"{vid_base}_frame{f_idx}.jpg"
                        save_path = os.path.join(output_root, "processed", label_name, save_name)
                        
                        # Resize to standard 224x224 to save disk space
                        face_img = cv2.resize(face_img, (224, 224))
                        cv2.imwrite(save_path, face_img)
                        count += 1
                except Exception as e:
                    pass
                
            cap.release()

    # Process!
    process_list(real_videos, "real")
    process_list(fake_videos, "fake")
    
    print("✅ Preprocessing Complete! You can now train on 'data/processed'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Path where kaggle downloaded it
    parser.add_argument("--source", type=str, default=r"C:\Users\Amityush\.cache\kagglehub\datasets\xdxd003\ff-c23\versions\1")
    parser.add_argument("--dest", type=str, default="data")
    args = parser.parse_args()
    
    preprocess_full_dataset(args.source, args.dest)
