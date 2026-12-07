"""
Mohammad Bagher Mahdizadeh
src/dataset.py

Utilities for loading, inspecting, validating, splitting, and preparing
the Blood Cell Images dataset for PyTorch CNN training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional, Sequence, Any

import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from PIL import Image, UnidentifiedImageError

from sklearn.model_selection import train_test_split



# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_CLASS_NAMES: Tuple[str, ...] = (
    "EOSINOPHIL",
    "LYMPHOCYTE",
    "MONOCYTE",
    "NEUTROPHIL",
)

DEFAULT_SPLITS: Tuple[str, ...] = (
    "TRAIN",
    "TEST",
    "TEST_SIMPLE",
)

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
)


# ---------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetPaths:
    """
    Stores the important dataset paths.
    """

    root: Path
    train: Path
    test: Path
    test_simple: Path


@dataclass
class DatasetBundle:
    """
    Stores PyTorch Dataset objects and useful metadata.
    """

    train_dataset: Subset
    val_dataset: Subset
    test_dataset: datasets.ImageFolder
    test_simple_dataset: Optional[datasets.ImageFolder]

    class_names: List[str]
    class_to_idx: Dict[str, int]

    train_indices: List[int]
    val_indices: List[int]


@dataclass
class DataLoaderBundle:
    """
    Stores PyTorch DataLoader objects and useful metadata.
    """

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    test_simple_loader: Optional[DataLoader]

    class_names: List[str]
    class_to_idx: Dict[str, int]


# ---------------------------------------------------------------------
# Path and structure utilities
# ---------------------------------------------------------------------

def get_dataset_paths(root_dir: str | Path) -> DatasetPaths:

    root = Path(root_dir).expanduser().resolve()

    return DatasetPaths(
        root=root,
        train=root / "TRAIN",
        test=root / "TEST",
        test_simple=root / "TEST_SIMPLE",
    )


def validate_dataset_structure(
    root_dir: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    splits: Sequence[str] = DEFAULT_SPLITS,
    strict: bool = True,
) -> Dict[str, List[str]]:

    root = Path(root_dir).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    missing: Dict[str, List[str]] = {}

    for split in splits:
        split_dir = root / split

        if not split_dir.exists():
            missing[split] = ["missing"]
            continue

        missing_classes = []

        for class_name in class_names:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                missing_classes.append(class_name)

        if missing_classes:
            missing[split] = missing_classes

    if strict and missing:
        message_lines = ["Dataset structure is incomplete:"]
        for split, items in missing.items():
            message_lines.append(f"  {split}: {items}")
        raise FileNotFoundError("\n".join(message_lines))

    return missing

# ---------------------------------------------------------------------
# Image listing, counting, and validation
# ---------------------------------------------------------------------

def is_supported_image_file(path: str | Path) -> bool:
    """
    Check whether a file has a supported image extension.
    """

    path = Path(path)
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def list_image_files(directory: str | Path) -> List[Path]:
    """
    Recursively list supported image files inside a directory.
    """

    directory = Path(directory).expanduser().resolve()

    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and is_supported_image_file(path)
    ]

    return sorted(files)


def count_images_by_class(
    split_dir: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
) -> Dict[str, int]:
    """
    Count images per class inside one split directory.

    Example:
        count_images_by_class("/path/to/Blood_Cell_Images/TRAIN")
    """

    split_dir = Path(split_dir).expanduser().resolve()

    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory does not exist: {split_dir}")

    counts: Dict[str, int] = {}

    for class_name in class_names:
        class_dir = split_dir / class_name

        if not class_dir.exists():
            counts[class_name] = -1
        else:
            counts[class_name] = len(list_image_files(class_dir))

    return counts


def count_images_all_splits(
    root_dir: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    splits: Sequence[str] = DEFAULT_SPLITS,
) -> Dict[str, Dict[str, int]]:
    """
    Count images per class for TRAIN, TEST, and TEST_SIMPLE.
    """

    root = Path(root_dir).expanduser().resolve()

    result: Dict[str, Dict[str, int]] = {}

    for split in splits:
        split_dir = root / split

        if split_dir.exists():
            result[split] = count_images_by_class(split_dir, class_names)
        else:
            result[split] = {class_name: -1 for class_name in class_names}

    return result

def class_count_dict(
        root_dir: str | Path,
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        splits: Sequence[str] = DEFAULT_SPLITS,
)->Dict[str, List[int|str]]:

    counts = count_images_all_splits(root_dir, class_names, splits)

    result = {"Split": [], "Total": []}

    for class_name in class_names:
        result[class_name] = []

    for split, split_count in counts.items():

        result["Split"].append(split)
        total = 0

        for class_name in class_names:

            count = split_count[class_name]
            result[class_name].append(count)

            total += count

        result["Total"].append(total)

    return result

def per_split_per_class_counts_dataframe(
    root_dir: str | Path,
    splits: Sequence[str] = DEFAULT_SPLITS,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
)->pd.DataFrame:

    counts = class_count_dict(root_dir, class_names, splits)

    return pd.DataFrame(counts)


def class_ratio_dataframe(
    split_dir: str | Path
) -> pd.DataFrame:

    counts = count_images_by_class(split_dir=split_dir)
    nonzero_counts = list(counts.values())

    if not nonzero_counts:
        return pd.DataFrame()

    nonzero_counts = np.array(nonzero_counts)
    nonzero_counts_ratio = nonzero_counts / sum(nonzero_counts)
    data = {"Class": counts.keys(), "Count": nonzero_counts, "Percentage": nonzero_counts_ratio}

    return pd.DataFrame(data)


def find_invalid_images(
    root_dir: str | Path,
) -> Dict[str, List[str]]:
    """
    Find corrupted images and unsupported files.

    This function scans all files under root_dir.

    Returns
    -------
    result:
        {
            "corrupted_images": [...],
            "unsupported_files": [...]
        }
    """

    root = Path(root_dir).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")

    corrupted_images: List[str] = []
    unsupported_files: List[str] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        # Ignore common hidden files.
        if path.name.startswith("."):
            unsupported_files.append(str(path))
            continue

        if not is_supported_image_file(path):
            unsupported_files.append(str(path))
            continue

        try:
            with Image.open(path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            corrupted_images.append(str(path))

    return {
        "corrupted_images": corrupted_images,
        "unsupported_files": unsupported_files,
    }


# ---------------------------------------------------------------------
# Image statistics
# ---------------------------------------------------------------------

def collect_image_metadata(
    root_dir: str | Path,
    max_images: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Collect metadata about images.

    Information collected:
        - path
        - split
        - class_name
        - width
        - height
        - mode

    """

    root = Path(root_dir).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    image_paths = list_image_files(root)

    if max_images is not None:
        image_paths = image_paths[:max_images]

    metadata: List[Dict[str, Any]] = []

    for path in image_paths:
        try:
            relative_parts = path.relative_to(root).parts

            if len(relative_parts) < 3:
                continue

            split = relative_parts[0]
            class_name = relative_parts[1]

            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode

            metadata.append(
                {
                    "path": str(path),
                    "split": split,
                    "class_name": class_name,
                    "width": width,
                    "height": height,
                    "mode": mode,
                }
            )

        except Exception:
            # to avoid notebook related issues
            continue

    return metadata

def calculate_image_rgb_mean_std(
    root_dir: str | Path,
    image_size: int = 128,
    batch_size: int = 32,
) -> dict[str, Tuple[Any]]:
    """
    Calculate RGB mean and standard deviation for images inside root_dir.

    root_dir should usually be the TRAIN directory, not the full dataset root.
    Example:
        /path/to/Blood_Cell_Images/TRAIN
    """

    root = Path(root_dir).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    stats_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    dataset = datasets.ImageFolder(
        root=str(root),
        transform=stats_transform,
        is_valid_file=lambda path: is_supported_image_file(path),
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    channel_sum = torch.zeros(3)
    channel_squared_sum = torch.zeros(3)
    num_pixels = 0

    for images, _ in dataloader:
        channel_sum += images.sum(dim=(0, 2, 3))
        channel_squared_sum += (images ** 2).sum(dim=(0, 2, 3))

        batch_size_current = images.size(0)
        height = images.size(2)
        width = images.size(3)

        num_pixels += batch_size_current * height * width

    mean = channel_sum / num_pixels

    std = torch.sqrt((channel_squared_sum / num_pixels) - (mean ** 2))

    return {
        "mean": tuple(mean.tolist()),
        "std": tuple(std.tolist()),
    }

# ---------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------

def build_transforms(
    image_size: int = 128,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    use_augmentation: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Build training and evaluation transformations.

    Training transform may include augmentation.
    Evaluation transform should not include random augmentation.

    Parameters
    ----------
    image_size:
        Final image size.
    mean, std:
        Normalization values for RGB channels.

    use_augmentation:
        Whether to use random augmentations in the training transform.

    Returns
    -------
    train_transform, eval_transform
    """

    if use_augmentation:
        train_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.15, contrast=0.15)],
                    p=0.3,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    return train_transform, eval_transform


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> torch.Tensor:
    """
    Reverse normalization for visualization.

    Input tensor shape:
        [C, H, W] or [B, C, H, W]

    Returns a tensor clipped to [0, 1].
    """

    if tensor.ndim not in (3, 4):
        raise ValueError("Expected tensor with shape [C,H,W] or [B,C,H,W].")

    device = tensor.device
    dtype = tensor.dtype

    mean_tensor = torch.tensor(mean, device=device, dtype=dtype)
    std_tensor = torch.tensor(std, device=device, dtype=dtype)

    if tensor.ndim == 3:
        mean_tensor = mean_tensor[:, None, None]
        std_tensor = std_tensor[:, None, None]
    else:
        mean_tensor = mean_tensor[None, :, None, None]
        std_tensor = std_tensor[None, :, None, None]

    result = tensor * std_tensor + mean_tensor
    return torch.clamp(result, 0.0, 1.0)


# ---------------------------------------------------------------------
# Dataset and DataLoader construction
# ---------------------------------------------------------------------

def create_imagefolder_dataset(
    directory: str | Path,
    transform: Optional[transforms.Compose] = None,
) -> datasets.ImageFolder:
    """
    Create an ImageFolder dataset.
    """

    directory = Path(directory).expanduser().resolve()

    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")

    dataset = datasets.ImageFolder(
        root=str(directory),
        transform=transform,
        is_valid_file=lambda path: is_supported_image_file(path)
    )

    return dataset


def stratified_train_val_split(
    targets: Sequence[int],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """
    Create stratified train/validation indices.

    Parameters
    ----------
    targets: List of class indices.
    val_ratio: Fraction of TRAIN folder used for validation.
    seed: Random seed for reproducibility.

    Returns
    -------
    train_indices, val_indices
    """

    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")

    indices = list(range(len(targets)))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_ratio,
        random_state=seed,
        shuffle=True,
        stratify=targets,
    )

    return list(train_indices), list(val_indices)


def assert_same_class_mapping(
    reference: datasets.ImageFolder,
    other: datasets.ImageFolder,
    other_name: str,
) -> None:
    """
    Make sure two ImageFolder datasets use the same class-to-index mapping.
    """

    if reference.class_to_idx != other.class_to_idx:
        raise ValueError(
            f"Class mapping mismatch between TRAIN and {other_name}.\n"
            f"TRAIN mapping: {reference.class_to_idx}\n"
            f"{other_name} mapping: {other.class_to_idx}"
        )


def create_datasets(
    root_dir: str | Path,
    image_size: int = 128,
    val_ratio: float = 0.2,
    seed: int = 42,
    use_augmentation: bool = True,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    include_test_simple: bool = True,
) -> DatasetBundle:
    """
    Create train, validation, test, and optional test_simple datasets.

    Important implementation detail:
    I create two ImageFolder datasets from TRAIN:
        - one with training transforms
        - one with evaluation transforms

    Then the same train/validation indices will be applied to them.
    This is due to having separate transforms for trae/validation splits.
    """

    paths = get_dataset_paths(root_dir)

    validate_dataset_structure(
        paths.root,
        class_names=DEFAULT_CLASS_NAMES,
        splits=("TRAIN", "TEST"),
        strict=True
    )

    train_transform, eval_transform = build_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        use_augmentation=use_augmentation
    )

    train_full_augmented = create_imagefolder_dataset(
        paths.train,
        transform=train_transform,
    )

    train_full_eval = create_imagefolder_dataset(
        paths.train,
        transform=eval_transform,
    )

    test_dataset = create_imagefolder_dataset(
        paths.test,
        transform=eval_transform,
    )

    assert_same_class_mapping(
        reference=train_full_augmented,
        other=train_full_eval,
        other_name="TRAIN_EVAL_COPY",
    )

    assert_same_class_mapping(
        reference=train_full_augmented,
        other=test_dataset,
        other_name="TEST",
    )

    train_indices, val_indices = stratified_train_val_split(
        targets=train_full_augmented.targets,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_dataset = Subset(train_full_augmented, train_indices)
    val_dataset = Subset(train_full_eval, val_indices)

    test_simple_dataset: Optional[datasets.ImageFolder] = None

    if include_test_simple and paths.test_simple.exists():
        test_simple_dataset = create_imagefolder_dataset(
            paths.test_simple,
            transform=eval_transform,
        )

        assert_same_class_mapping(
            reference=train_full_augmented,
            other=test_simple_dataset,
            other_name="TEST_SIMPLE",
        )

    return DatasetBundle(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        test_simple_dataset=test_simple_dataset,
        class_names=train_full_augmented.classes,
        class_to_idx=train_full_augmented.class_to_idx,
        train_indices=train_indices,
        val_indices=val_indices,
    )


def create_dataloaders(
    root_dir: str | Path,
    image_size: int = 128,
    batch_size: int = 32,
    val_ratio: float = 0.2,
    seed: int = 42,
    use_augmentation: bool = True,
    num_workers: int = 2,
    pin_memory: Optional[bool] = None,
    include_test_simple: bool = True,
    mean: Sequence[float] = None,
    std: Sequence[float] = None,
) -> DataLoaderBundle:
    """
    Create DataLoaders for training, validation, test, and optional test_simple.

    Training loader is shuffled.
    Validation and test loaders are not shuffled.

    Parameters
    ----------
    root_dir:
        Path to Blood_Cell_Images directory.

    image_size:
        Image size after resizing.

    batch_size:
        Number of images per batch.

    val_ratio:
        Fraction of TRAIN folder used as validation.

    seed:
        Random seed for train/validation split.

    use_augmentation:
        Whether to augment training images.

    num_workers:
        Number of worker processes for loading data.
        For 8 GB RAM, start with 2.

    pin_memory:
        If None, automatically set to True when CUDA is available.

    include_test_simple:
        Whether to create a loader for TEST_SIMPLE.

    mean, std:
        Normalization parameters.

    Returns
    -------
    DataLoaderBundle
    """

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    if mean is None or std is None:
        stat = calculate_image_rgb_mean_std(root_dir=root_dir / 'TRAIN',
                                     image_size=image_size
                                     )
        mean, std = stat['mean'], stat['std']

    dataset_bundle = create_datasets(
        root_dir=root_dir,
        image_size=image_size,
        val_ratio=val_ratio,
        seed=seed,
        use_augmentation=use_augmentation,
        mean=mean,
        std=std,
        include_test_simple=include_test_simple
    )

    train_loader = DataLoader(
        dataset_bundle.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        dataset_bundle.val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        dataset_bundle.test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_simple_loader: Optional[DataLoader] = None

    if dataset_bundle.test_simple_dataset is not None:
        test_simple_loader = DataLoader(
            dataset_bundle.test_simple_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

    return DataLoaderBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        test_simple_loader=test_simple_loader,
        class_names=dataset_bundle.class_names,
        class_to_idx=dataset_bundle.class_to_idx,
    )


# ---------------------------------------------------------------------
# Batch inspection and reproducibility
# ---------------------------------------------------------------------

def inspect_loader_batch(
    loader: DataLoader
) -> Dict[str, Any]:
    """
    demonstrate one batch from a DataLoader.
    """

    images, labels = next(iter(loader))

    label_counts = Counter(labels.tolist())

    return {
        "images_shape": tuple(images.shape),
        "labels_shape": tuple(labels.shape),
        "images_dtype": str(images.dtype),
        "labels_dtype": str(labels.dtype),
        "images_min": float(images.min().item()),
        "images_max": float(images.max().item()),
        "label_counts": dict(label_counts),
    }


def get_dataset_targets_from_subset(subset: Subset) -> List[int]:
    """
    Extract target labels from a torch.utils.data.Subset.
    """

    base_dataset = subset.dataset

    if not hasattr(base_dataset, "targets"):
        raise AttributeError("Base dataset does not have 'targets' attribute.")

    return [base_dataset.targets[i] for i in subset.indices]


def count_subset_classes(
    subset: Subset
) -> Dict[str, int]:
    """
    Count class occurrences inside a Subset.
    """

    targets = get_dataset_targets_from_subset(subset)
    counts = Counter(targets)
    class_names = subset.dataset.classes

    return {
        class_name: counts.get(class_idx, 0)
        for class_idx, class_name in enumerate(class_names)
    }