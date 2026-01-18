import kagglehub
import os
import shutil
import glob
import random

def download_and_setup():
    print("🚀 Starting Download of FaceForensics++ (Subset)...")
    print("⚠️ This is ~17GB. Please be patient!")
    
    # 1. Download
    path = kagglehub.dataset_download("xdxd003/ff-c23")
    print(f"✅ Download complete! Location: {path}")
    
    # 2. Organize
    print("📂 Organizing data into 'data/train'...")
    
    dest_dir = "data"
    os.makedirs(os.path.join(dest_dir, "train", "real"), exist_ok=True)
    os.makedirs(os.path.join(dest_dir, "train", "fake"), exist_ok=True)
    
    # We need to find where the mp4s are in that downloaded folder
    # We will search recursively
    all_videos = glob.glob(os.path.join(path, "**", "*.mp4"), recursive=True)
    
    if not all_videos:
        print("❌ No .mp4 files found in the downloaded path.")
        return

    print(f"Found {len(all_videos)} total videos.")
    
    # Heuristic: 'original' usually implies real. 'deepfake', 'manipulated' implies fake.
    # In 'xdxd003/ff-c23', the structure might vary.
    # Let's try to be smart or just ask user to verify.
    # But usually: "original_sequences" vs "manipulated_sequences"
    
    real_videos = [v for v in all_videos if "original" in v.lower() or "youtube" in v.lower()]
    fake_videos = [v for v in all_videos if "manipulated" in v.lower() or "deepfakes" in v.lower()]
    
    # If heuristic fails (e.g. flat directory), we might just take 1/2 and 1/2? No that's dangerous.
    # If the counts are 0, we list what we found
    if len(real_videos) == 0 and len(fake_videos) == 0:
        print("⚠️ Could not auto-detect Real/Fake based on filenames. Copying 50 random videos to 'data/train/real' just for testing structure (You might need to fix this manually!)")
        real_videos = all_videos[:50]
        fake_videos = all_videos[50:100]
    
    # Take a subset for the Hackathon (50 each)
    if len(real_videos) > 50:
         real_videos = random.sample(real_videos, 50)
    if len(fake_videos) > 50:
         fake_videos = random.sample(fake_videos, 50)
         
    print(f"Copying {len(real_videos)} Real and {len(fake_videos)} Fake videos to project...")
    
    for vid in real_videos:
        shutil.copy(vid, os.path.join(dest_dir, "train", "real", os.path.basename(vid)))
        
    for vid in fake_videos:
        shutil.copy(vid, os.path.join(dest_dir, "train", "fake", os.path.basename(vid)))
        
    print("✅ Setup Data Complete! You can now run 'python src/train.py'")

if __name__ == "__main__":
    download_and_setup()
