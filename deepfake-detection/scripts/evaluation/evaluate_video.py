import argparse
import torch
from torch.utils.data import DataLoader

from src.models.video_temporal import TransformerTemporal
from src.data_processing.video_loader import VideoFrameDataset
from src.data_processing.augmentation import build_video_transforms
from src.utils.metrics import compute_accuracy, compute_auc


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate temporal video model")
    parser.add_argument("--annotations", type=str, default="data/annotations/video_labels.csv")
    parser.add_argument("--root", type=str, default="data/raw/videos")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/video_temporal/best_model.pth")
    parser.add_argument("--clip-len", type=int, default=32)
    parser.add_argument("--frame-rate", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = VideoFrameDataset(
        root=args.root,
        annotations=args.annotations,
        clip_len=args.clip_len,
        frame_rate=args.frame_rate,
        transform=build_video_transforms(),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = TransformerTemporal()
    state = torch.load(args.checkpoint, map_location="cpu") if args.checkpoint else None
    if state:
        model.load_state_dict(state.get("model", state))
    model.eval()

    all_logits, all_labels = [], []
    with torch.no_grad():
        for clips, labels in loader:
            logits = model(clips)
            all_logits.append(logits)
            all_labels.append(labels)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    acc = compute_accuracy(logits, labels)
    auc = compute_auc(logits, labels)
    print({"accuracy": acc, "auc": auc})


if __name__ == "__main__":
    main()
