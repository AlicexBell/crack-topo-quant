import csv
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class DeepCrackDataset(Dataset):
    """PyTorch Dataset for DeepCrack binary segmentation using frozen split CSVs."""

    def __init__(
        self,
        csv_path: str | Path,
        image_size: tuple[int, int] = (384, 384),
        is_train: bool = False,
    ):
        self.csv_path = Path(csv_path)
        self.image_size = image_size  # (H, W)
        self.is_train = is_train
        self.samples: list[tuple[str, str]] = []

        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append((row["image_path"], row["mask_path"]))

        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        img_path, mask_path = self.samples[idx]

        with Image.open(img_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as mk:
            mask = mk.convert("L")

        # 1. Apply identical geometric augmentations BEFORE resizing (training only)
        if self.is_train:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            k = random.randint(0, 3)
            if k > 0:
                angle = k * 90
                image = TF.rotate(image, angle, expand=True)
                mask = TF.rotate(mask, angle, expand=True)

        # 2. Resize image (bilinear) and mask (nearest-neighbor to preserve {0, 255})
        image = TF.resize(image, list(self.image_size), interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, list(self.image_size), interpolation=TF.InterpolationMode.NEAREST)

        img_tensor = TF.to_tensor(image)
        img_tensor = TF.normalize(img_tensor, mean=self.mean, std=self.std)

        # 3. Binarize {0, 255} -> {0, 1} as int64 (long) for CrossEntropyLoss
        mask_arr = (np.asarray(mask, dtype=np.uint8) > 127).astype(np.int64)
        mask_tensor = torch.from_numpy(mask_arr)

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "image_id": Path(img_path).stem,
            "image_path": img_path,
        }