from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def load_class_names(data_root: str | Path):
    class_file = Path(data_root) / "class_names.txt"
    if not class_file.exists():
        return []
    return [
        line.strip()
        for line in class_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class VOCSegmentation(Dataset):
    """VOC-style semantic segmentation dataset.

    Expected layout:
      root/JPEGImages/*.jpg
      root/SegmentationClass/*.png
      root/ImageSets/Segmentation/train.txt
      root/ImageSets/Segmentation/val.txt

    Split txt can contain either image ids, image paths, or image-mask pairs.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        image_size: tuple[int, int] = (224, 224),
        mean: Iterable[float] = (0.485, 0.456, 0.406),
        std: Iterable[float] = (0.229, 0.224, 0.225),
    ):
        self.root = Path(data_root)
        self.split = split
        self.image_size = tuple(image_size)
        self.mean = tuple(mean)
        self.std = tuple(std)

        self.image_dir = self.root / "JPEGImages"
        self.mask_dir = self.root / "SegmentationClass"
        self.split_file = self._find_split_file(split)
        self.samples = self._load_samples()

        if not self.samples:
            raise RuntimeError(f"No samples found in {self.split_file}")

    def _find_split_file(self, split: str):
        candidates = [
            self.root / "ImageSets" / "Segmentation" / f"{split}.txt",
            self.root / "ImageSets" / f"{split}.txt",
            self.root / f"{split}.txt",
        ]
        for path in candidates:
            if path.exists():
                return path
        checked = "\n".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Cannot find split file for '{split}'. Checked:\n{checked}")

    def _load_samples(self):
        samples: list[tuple[Path, Path]] = []
        for raw_line in self.split_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) >= 2:
                image_path = self._resolve_image(parts[0])
                mask_path = self._resolve_mask(parts[1])
            else:
                image_path = self._resolve_image(parts[0])
                mask_path = self._resolve_mask(parts[0])

            samples.append((image_path, mask_path))
        return samples

    def _resolve_image(self, value: str):
        value_path = Path(value.replace("\\", "/"))
        candidates: list[Path] = []

        if value_path.suffix:
            if value_path.is_absolute():
                candidates.append(value_path)
            candidates.extend([self.root / value_path, self.image_dir / value_path.name])
        else:
            candidates.extend(self.image_dir / f"{value_path.name}{ext}" for ext in IMAGE_EXTENSIONS)

        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(f"Cannot find image for '{value}' under {self.image_dir}")

    def _resolve_mask(self, value: str):
        value_path = Path(value.replace("\\", "/"))
        candidates: list[Path] = []

        if value_path.suffix:
            if value_path.is_absolute():
                candidates.append(value_path)
            candidates.extend([self.root / value_path, self.mask_dir / value_path.name])
        else:
            candidates.append(self.mask_dir / f"{value_path.name}.png")

        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(f"Cannot find mask for '{value}' under {self.mask_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)
        if mask.mode not in ("L", "P", "I"):
            mask = mask.convert("L")

        image = TF.resize(image, self.image_size, interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.image_size, interpolation=InterpolationMode.NEAREST)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)
        mask_tensor = torch.as_tensor(np.array(mask), dtype=torch.long)

        return image_tensor, mask_tensor
