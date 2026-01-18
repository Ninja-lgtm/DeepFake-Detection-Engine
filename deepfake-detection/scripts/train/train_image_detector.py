import argparse
from pathlib import Path

from src.models.image_detection import CNNSimpleDetector, EfficientNetDetector


def parse_args():
    parser = argparse.ArgumentParser(description="Train image-level detector")
    parser.add_argument("--config", type=str, default="configs/image_detection.yaml")
    parser.add_argument("--model", type=str, choices=["cnn", "efficientnet"], default="efficientnet")
    return parser.parse_args()


def main():
    args = parse_args()
    Path("logs/training").mkdir(parents=True, exist_ok=True)
    model = EfficientNetDetector() if args.model == "efficientnet" else CNNSimpleDetector()
    # Placeholder: integrate dataloaders, loss, optimizer, and training loop.
    print(f"Loaded config {args.config} and initialized {model.__class__.__name__}")


if __name__ == "__main__":
    main()
