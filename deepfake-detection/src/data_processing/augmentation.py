from typing import Callable, List

import torchvision.transforms as T


def build_image_transforms(image_size: int = 224) -> Callable:
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_video_transforms(image_size: int = 224) -> Callable:
    def _transform(frames: List):
        tensor_frames = []
        transform = T.Compose(
            [
                T.ToPILImage(),
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        for frame in frames:
            tensor_frames.append(transform(frame))
        return tensor_frames

    return _transform
