import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Train joint image+temporal model")
    parser.add_argument("--image-config", type=str, default="configs/image_detection.yaml")
    parser.add_argument("--video-config", type=str, default="configs/video_temporal.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    # Placeholder: combine spatial and temporal branches with fusion logic.
    print(f"Joint training with {args.image_config} and {args.video_config}")


if __name__ == "__main__":
    main()
