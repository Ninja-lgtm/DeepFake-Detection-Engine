import torch


def normalize_frames(frames: torch.Tensor) -> torch.Tensor:
    """Normalize frames in a clip to zero mean and unit variance per channel."""
    mean = frames.mean(dim=(0, 1, 2), keepdim=True)
    std = frames.std(dim=(0, 1, 2), keepdim=True) + 1e-6
    return (frames - mean) / std
