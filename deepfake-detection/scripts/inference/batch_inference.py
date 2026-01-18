import argparse
from pathlib import Path

import torch

from src.models.image_detection import EfficientNetDetector
from src.data_processing.image_loader import ImageDataset
from src.data_processing.augmentation import build_image_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Run batch inference on images")
    parser.add_argument("images", type=str, help="Directory with images")
    parser.add_argument("--annotations", type=str, default="data/annotations/image_labels.csv")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/image_detection/best_model.pth")
    return parser.parse_args()


def main():
    args = parse_args()
    model = EfficientNetDetector()
    if Path(args.checkpoint).exists():
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state))
    model.eval()

    dataset = ImageDataset(root=args.images, annotations=args.annotations, transform=build_image_transforms())
    results = []
    with torch.no_grad():
        for image, label in dataset:
            logits = model(image.unsqueeze(0))
            probs = logits.softmax(dim=1)[0]
            pred_label = "fake" if probs[1] >= 0.5 else "real"
            results.append({"target": int(label), "pred": pred_label, "probabilities": probs.tolist()})
    print(results)


if __name__ == "__main__":
    main()
