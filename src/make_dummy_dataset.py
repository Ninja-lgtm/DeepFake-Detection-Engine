import os
import cv2
import glob
import argparse
from tqdm import tqdm
from src.preprocessing import VideoPreprocessor

def create_synthetic_dataset(source_dir, output_dir):
    """
    Creates a synthetic dataset for demonstration training.
    1. Reads videos from source_dir.
    2. Extracts frames -> Saved to 'train/real'
    3. Applies Gaussian Blur/Noise -> Saved to 'train/fake'
    """
    preprocessor = VideoPreprocessor()
    
    # Create Dirs
    for split in ['train', 'val']:
        os.makedirs(os.path.join(output_dir, split, 'real'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'fake'), exist_ok=True)
        
    # Get videos (mp4, avi, mov)
    videos = []
    for ext in ['*.mp4', '*.avi', '*.mov']:
        videos.extend(glob.glob(os.path.join(source_dir, ext)))
        
    if not videos:
        print(f"No videos found in {source_dir}. Please put some .mp4 files there!")
        return
        
    print(f"Generating Synthetic Data from {len(videos)} videos...")
    
    # Process
    total_frames = 0
    
    for vid_path in videos:
        vid_name = os.path.splitext(os.path.basename(vid_path))[0]
        
        # Extract frames
        # We use a higher framerate to get more data
        frames, _ = preprocessor.extract_frames(vid_path, frame_rate=2)
        
        for i, frame in enumerate(tqdm(frames, desc=f"Processing {vid_name}")):
            # Decide split (80% train, 20% val)
            split = 'train' if i % 5 != 0 else 'val'
            
            # Save Real
            save_name = f"{vid_name}_frame_{i}.jpg"
            real_path = os.path.join(output_dir, split, 'real', save_name)
            
            # Convert RGB back to BGR for opencv saving
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(real_path, frame_bgr)
            
            # Create Fake (Apply Blur + Noise)
            # This teaches the model to detect "Low Quality" or "Blurry artifacts" as fake
            # It's a heuristic for the hackathon demo.
            fake_frame = cv2.GaussianBlur(frame_bgr, (15, 15), 0)
            
            fake_path = os.path.join(output_dir, split, 'fake', save_name)
            cv2.imwrite(fake_path, fake_frame)
            
            total_frames += 1
            
    print(f"Done! Created {total_frames*2} images (Real + Fake) in {output_dir}")
    print("You can now run 'python src/train.py'!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="data_source", help="Folder containing raw real videos")
    parser.add_argument("--output", type=str, default="data", help="Output dataset folder")
    args = parser.parse_args()
    
    if not os.path.exists(args.source):
        os.makedirs(args.source)
        print(f"Created {args.source}. Please put 1 or 2 small videos inside it and run this script again.")
    else:
        create_synthetic_dataset(args.source, args.output)
