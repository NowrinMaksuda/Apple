"""
Dataset utilities for an apple fruit disease dataset, or any
ImageFolder-style dataset with the six class subfolders below.

Expected directory layout:

    data/
      train/
        Apple_Scab/*.jpg
        Black_Rot/*.jpg
        Cedar_Apple_Rust/*.jpg
        Powdery_Mildew/*.jpg
        Bitter_Rot/*.jpg
        Healthy_Apple/*.jpg
      val/
        ... same subfolders ...
      test/
        ... same subfolders ...

No dataset is bundled with this project. Point this at your own
collected/labelled images (or a public apple disease dataset such as
PlantVillage's apple subset, re-organised into this layout) before
training.
"""

from __future__ import annotations

import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = [
    "Apple_Scab",
    "Black_Rot",
    "Cedar_Apple_Rust",
    "Powdery_Mildew",
    "Bitter_Rot",
    "Healthy_Apple",
]


def build_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_dataloaders(data_root: str, batch_size: int = 16, num_workers: int = 4):
    splits = {}
    for split in ("train", "val", "test"):
        split_dir = os.path.join(data_root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"Expected split directory '{split_dir}' not found. "
                "See app/dataset.py docstring for the expected layout."
            )
        ds = datasets.ImageFolder(split_dir, transform=build_transforms(train=(split == "train")))
        shuffle = split == "train"
        splits[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=True,
        )
    return splits
    