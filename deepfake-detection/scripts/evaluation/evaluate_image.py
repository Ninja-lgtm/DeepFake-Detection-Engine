import argparse
import torch
from torch.utils.data import DataLoader

from src.models.image_detection import EfficientNetDetector
from src.data_processing.image_loader import ImageDataset
from src.data_processing.augmentation import build_image_transforms
from src.utils.metrics import compute_accuracy, compute_auc


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate image detector")
    parser.add_argument("--annotations", type=str, default="data/annotations/image_labels.csv")
    parser.add_argument("--root", type=str, default="data/raw/images")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/image_detection/best_model.pth")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = ImageDataset(root=args.root, annotations=args.annotations, transform=build_image_transforms())
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    model = EfficientNetDetector()
    state = torch.load(args.checkpoint, map_location="cpu") if args.checkpoint else None
    if state:
        model.load_state_dict(state.get("model", state))
    model.eval()

    all_logits, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            all_logits.append(logits)
            all_labels.append(labels)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    acc = compute_accuracy(logits, labels)
    auc = compute_auc(logits, labels)
    print({"accuracy": acc, "auc": auc})


if __name__ == "__main__":
    main()
