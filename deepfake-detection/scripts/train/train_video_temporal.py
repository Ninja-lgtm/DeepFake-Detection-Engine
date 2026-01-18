import argparse
from pathlib import Path

from src.models.video_temporal import LSTMTemporal, TransformerTemporal


def parse_args():
    parser = argparse.ArgumentParser(description="Train temporal video model")
    parser.add_argument("--config", type=str, default="configs/video_temporal.yaml")
    parser.add_argument("--model", type=str, choices=["lstm", "transformer"], default="transformer")
    return parser.parse_args()


def main():
    args = parse_args()
    Path("logs/training").mkdir(parents=True, exist_ok=True)
    model = TransformerTemporal() if args.model == "transformer" else LSTMTemporal()
    # Placeholder: integrate dataloaders, loss, optimizer, and training loop.
    print(f"Loaded config {args.config} and initialized {model.__class__.__name__}")


if __name__ == "__main__":
    main()
