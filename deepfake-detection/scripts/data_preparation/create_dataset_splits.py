import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser(description="Create train/val/test splits for annotations")
    parser.add_argument("--annotations", type=str, default="data/annotations/image_labels.csv")
    parser.add_argument("--output", type=str, default="data/annotations")
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.annotations)
    train_df, temp_df = train_test_split(df, test_size=args.val_size + args.test_size, random_state=args.seed, stratify=df["label"])
    relative_test = args.test_size / (args.val_size + args.test_size)
    val_df, test_df = train_test_split(temp_df, test_size=relative_test, random_state=args.seed, stratify=temp_df["label"])

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)
    print({"train": len(train_df), "val": len(val_df), "test": len(test_df)})


if __name__ == "__main__":
    main()
