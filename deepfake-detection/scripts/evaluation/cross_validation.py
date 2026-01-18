import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-validation scaffold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--config", type=str, default="configs/image_detection.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    # Placeholder: implement k-fold split, training, and aggregation of metrics.
    print(f"Running {args.folds}-fold CV with {args.config}")


if __name__ == "__main__":
    main()
