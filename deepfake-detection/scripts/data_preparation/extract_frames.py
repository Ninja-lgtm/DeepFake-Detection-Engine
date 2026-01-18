import argparse
from pathlib import Path
import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames from videos")
    parser.add_argument("--input", type=str, default="data/raw/videos")
    parser.add_argument("--output", type=str, default="data/processed/frames")
    parser.add_argument("--frame-rate", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for video_path in input_dir.glob("*.mp4"):
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 1
        step = max(int(fps // args.frame_rate), 1)
        frame_idx = 0
        saved = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                frame_name = f"{video_path.stem}_frame{frame_idx:05d}.jpg"
                cv2.imwrite(str(output_dir / frame_name), frame)
                saved += 1
            frame_idx += 1
        cap.release()
        print(f"Extracted {saved} frames from {video_path.name}")


if __name__ == "__main__":
    main()
