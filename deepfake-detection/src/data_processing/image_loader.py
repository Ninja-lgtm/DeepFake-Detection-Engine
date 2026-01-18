from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class ImageDataset(Dataset):
    """Image-level dataset using an annotations CSV with filename and label columns."""

    def __init__(self, root: str, annotations: str, transform: Optional[Callable] = None):
        self.root = Path(root)
        self.df = pd.read_csv(annotations)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self.root / row["filename"]
        label = 1 if row["label"].lower() == "fake" else 0
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
