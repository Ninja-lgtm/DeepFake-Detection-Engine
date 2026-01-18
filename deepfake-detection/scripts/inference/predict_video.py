import argparse
from pathlib import Path

import torch

from src.models.video_temporal import TransformerTemporal
from src.data_processing.video_loader import VideoFrameDataset
from src.data_processing.augmentation import build_video_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Predict deepfake label for a video")
    parser.add_argument("video", type=str, help="Path to input video")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/video_temporal/best_model.pth")
    parser.add_argument("--clip-len", type=int, default=32)
    parser.add_argument("--frame-rate", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    model = TransformerTemporal()
    if Path(args.checkpoint).exists():
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state))
    model.eval()

    loader = VideoFrameDataset(
        root=str(Path(args.video).parent),
        annotations=str(Path(args.video).parent / "dummy.csv"),
        clip_len=args.clip_len,
        frame_rate=args.frame_rate,
        transform=build_video_transforms(),
    )

    # Directly read frames from the single video path without relying on annotation file.
    clip = loader._read_frames(Path(args.video))
    clip = build_video_transforms()(clip)
    if len(clip) == 0:
        raise RuntimeError("No frames extracted from the video")
    batch = torch.stack(clip).unsqueeze(0)
    with torch.no_grad():
        logits = model(batch)
        probs = logits.softmax(dim=1)[0]
    label = "fake" if probs[1] >= 0.5 else "real"
    print({"label": label, "probabilities": probs.tolist()})


if __name__ == "__main__":
    main()
