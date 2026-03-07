"""
PyTorch Dataset classes.

Provides dataset implementations for:
  - AFM-only: loads preprocessed force curve arrays
  - Multimodal: loads both AFM curves and a randomly sampled histology patch

Both datasets read their record lists from the JSON split files
produced by build_dataset.py.
"""

import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import torchvision.transforms as T


# Standard ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_image_transforms(image_size: int = 224, augment: bool = False) -> T.Compose:
    """
    Return an image transform pipeline.

    Args:
        image_size: target image size in pixels (square)
        augment:    if True, add data augmentation for training
    """
    base = [T.Resize((image_size, image_size))]

    if augment:
        base += [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            T.RandomRotation(degrees=15)
        ]

    base += [
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ]

    return T.Compose(base)


class AFMDataset(Dataset):
    """
    Dataset for AFM-only experiments.

    Each item is a preprocessed force curve loaded from a .npy file.

    Args:
        records:  list of dicts with keys: sample_id, afm_path, label
    """

    def __init__(self, records: list):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]

        arr = np.load(record["afm_path"])
        # Each .npy is a 2D array (num_curves, 512); pick the specific curve
        if arr.ndim == 2:
            afm = arr[record["curve_idx"]].astype(np.float32)
        else:
            afm = arr.astype(np.float32)

        label = int(record["label"])
        sample_id = record["sample_id"]

        return {
            "afm": torch.tensor(afm),
            "label": torch.tensor(label, dtype=torch.long),
            "sample_id": sample_id
        }


class MultimodalDataset(Dataset):
    """
    Dataset for multimodal experiments.

    Each item is a force curve paired with one histology patch.
    Because each sample has many patches, a random patch is selected
    on each access during training to improve diversity.

    Args:
        records:      list of dicts with keys: sample_id, afm_path,
                      patch_paths (list), label
        image_size:   target image size
        augment:      whether to apply image augmentation
        deterministic: if True, always pick the first patch (for val/test)
    """

    def __init__(
        self,
        records: list,
        image_size: int = 224,
        augment: bool = False,
        deterministic: bool = False
    ):
        self.records = records
        self.transform = get_image_transforms(image_size, augment)
        self.deterministic = deterministic

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]

        # Load the specific curve from the 2D map array
        arr = np.load(record["afm_path"])
        afm = (arr[record["curve_idx"]] if arr.ndim == 2 else arr).astype(np.float32)

        # Load one patch from the list
        patch_paths = record["patch_paths"]
        if self.deterministic or len(patch_paths) == 1:
            patch_path = patch_paths[0]
        else:
            patch_path = random.choice(patch_paths)

        image = Image.open(patch_path).convert("RGB")
        image_tensor = self.transform(image)

        label = int(record["label"])
        sample_id = record["sample_id"]

        return {
            "afm": torch.tensor(afm),
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "sample_id": sample_id
        }
