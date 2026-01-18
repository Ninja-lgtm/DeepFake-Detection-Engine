import argparse
from pathlib import Path

from PIL import Image
import torch

from src.models.image_detection import EfficientNetDetector
from src.data_processing.augmentation import build_image_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Predict deepfake label for an image")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/image_detection/best_model.pth")
    return parser.parse_args()


def main():
    args = parse_args()
    model = EfficientNetDetector()
    if Path(args.checkpoint).exists():
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state))
    model.eval()

    transform = build_image_transforms()
    image = transform(Image.open(args.image).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(image)
        probs = logits.softmax(dim=1)[0]
    label = "fake" if probs[1] >= 0.5 else "real"
    print({"label": label, "probabilities": probs.tolist()})


if __name__ == "__main__":
    main()
