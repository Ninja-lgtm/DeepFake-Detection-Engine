import os
import shutil
import random
import glob
import argparse

def organize_ffpp(source_dir, dest_dir, num_videos=50):
    """
    Helps the user pick N random videos from FaceForensics++ folders
    and move them to our project's data/train/ structure.
    """
    # Common FF++ folder names
    real_source = os.path.join(source_dir, "original_sequences", "youtube", "c23", "videos")
    # Usually 'neural_textures', 'deepfakes', 'face2face', 'faceswap'
    # We'll just look for ANY subfolder in manipulated_sequences
    fake_root = os.path.join(source_dir, "manipulated_sequences")
    
    if not os.path.exists(real_source):
        print(f"Error: Could not find Real videos at {real_source}")
        print("Please check your FF++ path. expecting: source/original_sequences/youtube/c23/videos")
        return

    # Prepare Destination
    os.makedirs(os.path.join(dest_dir, "train", "real"), exist_ok=True)
    os.makedirs(os.path.join(dest_dir, "train", "fake"), exist_ok=True)
    
    # 1. Copy Real Videos
    print("Scanning Real videos...")
    real_videos = glob.glob(os.path.join(real_source, "*.mp4"))
    if len(real_videos) > num_videos:
        real_videos = random.sample(real_videos, num_videos)
    
    print(f"Copying {len(real_videos)} Real videos...")
    for vid in real_videos:
        shutil.copy(vid, os.path.join(dest_dir, "train", "real", os.path.basename(vid)))
        
    # 2. Copy Fake Videos
    # We grab from Deepfakes/c23/videos by default if exists
    fake_source = os.path.join(fake_root, "Deepfakes", "c23", "videos")
    if not os.path.exists(fake_source):
        # Try finding any folder
        print(f"Could not find Deepfakes at {fake_source}, searching generic...")
        all_fakes = glob.glob(os.path.join(fake_root, "*", "*", "videos", "*.mp4"))
    else:
        all_fakes = glob.glob(os.path.join(fake_source, "*.mp4"))
        
    if len(all_fakes) > num_videos:
        all_fakes = random.sample(all_fakes, num_videos)
        
    print(f"Copying {len(all_fakes)} Fake videos...")
    for vid in all_fakes:
        shutil.copy(vid, os.path.join(dest_dir, "train", "fake", os.path.basename(vid)))
        
    print("Done! You can now run python src/train.py")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffpp_path", type=str, required=True, help="Path to downloaded FaceForensics++ root folder")
    parser.add_argument("--dest", type=str, default="data", help="Where to project data")
    args = parser.parse_args()
    
    organize_ffpp(args.ffpp_path, args.dest)
