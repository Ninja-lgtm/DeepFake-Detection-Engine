from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
import cv2


class VideoFrameDataset(Dataset):
    """Loads videos and returns a fixed-length clip of frames."""

    def __init__(
        self,
        root: str,
        annotations: str,
        clip_len: int = 32,
        frame_rate: int = 30,
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.df = pd.read_csv(annotations)
        self.clip_len = clip_len
        self.frame_rate = frame_rate
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def _read_frames(self, path: Path) -> list:
        cap = cv2.VideoCapture(str(path))
        frames = []
        step = max(int(cap.get(cv2.CAP_PROP_FPS) // self.frame_rate), 1)
        idx = 0
        while len(frames) < self.clip_len and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            idx += 1
        cap.release()
        return frames

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self.root / row["filename"]
        label = 1 if row["label"].lower() == "fake" else 0
        frames = self._read_frames(path)
        if self.transform:
            frames = self.transform(frames)
        clip = torch.stack(frames) if len(frames) > 0 else torch.empty((0,))
        return clip, label
