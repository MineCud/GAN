"""Dataset loader for preprocessed anime face images."""

from pathlib import Path
from typing import Union

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class AnimeFaceDataset(Dataset):
    def __init__(self, root: Union[str, Path], image_size: int = 64, augment: bool = True):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}. "
                "Run scripts/download_data.py and scripts/preprocess.py first."
            )

        extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        self.files = sorted(
            p for p in self.root.iterdir() if p.suffix.lower() in extensions
        )
        if not self.files:
            raise FileNotFoundError(f"No images found in {self.root}")

        transform_list = [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
        ]
        if augment:
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            transform_list.append(
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05)
            )
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        self.transform = transforms.Compose(transform_list)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.files[idx]) as img:
            img = img.convert("RGB")
        return self.transform(img)
