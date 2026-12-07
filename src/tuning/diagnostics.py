"""
src/tuning/diagnostics.py

Mohammad Bagher Mahdizadeh

This files provides necessary functionality to analyze a model, find out it tendency toward
certain class and class distributions
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from data.dataset import is_supported_image_file, build_transforms


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

def _safe_name(text: str) -> str:
    """
    Convert a label or filename into a safe folder/file name.
    """

    text = str(text)
    text = re.sub(r"[^\w\-]+", "_", text)
    return text.strip("_")


def get_base_dataset(dataset: Any) -> Any:
    """
    Unwrap Subset objects until reaching the original base dataset.

    Usually, the base dataset is torchvision.datasets.ImageFolder.
    """

    while isinstance(dataset, Subset):
        dataset = dataset.dataset

    return dataset


def get_base_dataset_and_indices(dataset: Any) -> tuple[Any, list[int]]:
    """
    Return the base dataset and the corresponding base indices.

    This works with:
        ImageFolder
        Subset(ImageFolder)
        nested Subset objects

    The returned indices are always indices into the base dataset.
    """

    current_dataset = dataset
    indices = list(range(len(dataset)))

    while isinstance(current_dataset, Subset):
        indices = [int(current_dataset.indices[i]) for i in indices]
        current_dataset = current_dataset.dataset

    return current_dataset, indices


def get_class_names(dataset: Any) -> list[str]:
    """
    Extract class names from an ImageFolder or Subset(ImageFolder).
    """

    base_dataset = get_base_dataset(dataset)

    if hasattr(base_dataset, "classes"):
        return list(base_dataset.classes)

    raise AttributeError(
        "Could not find class names. Expected base dataset to have .classes."
    )


def get_image_path_from_dataset(dataset: Any, local_index: int) -> str:
    """
    Return image path for a local dataset index.

    local_index means:
        - if dataset is ImageFolder, index in ImageFolder
        - if dataset is Subset, index in the Subset
    """

    base_dataset, base_indices = get_base_dataset_and_indices(dataset)
    base_index = base_indices[local_index]

    if hasattr(base_dataset, "samples"):
        return str(base_dataset.samples[base_index][0])

    if hasattr(base_dataset, "imgs"):
        return str(base_dataset.imgs[base_index][0])

    return ""


def make_deterministic_loader(
    loader_or_dataset: DataLoader | Any,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    """
    Create a DataLoader with shuffle=False.
    """

    if isinstance(loader_or_dataset, DataLoader):
        dataset = loader_or_dataset.dataset
        batch_size = batch_size or loader_or_dataset.batch_size or 32
        num_workers = loader_or_dataset.num_workers if num_workers is None else num_workers
        pin_memory = loader_or_dataset.pin_memory if pin_memory is None else pin_memory
    else:
        dataset = loader_or_dataset
        batch_size = batch_size or 32
        num_workers = 0 if num_workers is None else num_workers
        pin_memory = False if pin_memory is None else pin_memory

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def make_eval_loader_from_subset(
    subset: Subset,
    image_size: int = 128,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> DataLoader:
    """
    Create a non-augmented evaluation loader from a Subset.

    This is useful for evaluating the TRAIN subset without augmentation.

    Your training subset normally uses training transforms with augmentation.
    This function rebuilds an ImageFolder with evaluation transforms and
    applies the same subset indices.
    """

    base_dataset, base_indices = get_base_dataset_and_indices(subset)

    if not hasattr(base_dataset, "root"):
        raise AttributeError(
            "Expected base dataset to have .root. This function is intended "
            "for Subset(ImageFolder)."
        )

    _, eval_transform = build_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        use_augmentation=False,
    )

    eval_base_dataset = datasets.ImageFolder(
        root=base_dataset.root,
        transform=eval_transform,
        is_valid_file=lambda path: is_supported_image_file(path),
    )

    if hasattr(base_dataset, "class_to_idx"):
        if eval_base_dataset.class_to_idx != base_dataset.class_to_idx:
            raise ValueError(
                "Class mapping mismatch between original and evaluation dataset."
            )

    eval_subset = Subset(eval_base_dataset, base_indices)

    return DataLoader(
        dataset=eval_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


# ---------------------------------------------------------------------
# Prediction diagnostics
# ---------------------------------------------------------------------

@torch.no_grad()
def save_prediction_diagnostics_csv(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device | str,
    output_csv: str | Path,
    class_names: Optional[list[str]] = None,
    include_loss: bool = True,
) -> pd.DataFrame:
    """
    Save per-image prediction diagnostics.

    The output CSV includes:
        - image path
        - true label
        - predicted label
        - correctness
        - per-sample cross-entropy loss
        - top-1 probability
        - top-2 probability
        - margin = top1_probability - top2_probability
        - probability of every class

    Important:
        dataloader should have shuffle=False.
    """

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    model.to(device)

    dataset = dataloader.dataset
    class_names = class_names or get_class_names(dataset)

    rows: list[dict[str, Any]] = []
    global_index = 0

    for images, labels in tqdm(dataloader, desc=f"Saving predictions: {output_csv.name}"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)

        top_probs, top_indices = torch.topk(probabilities, k=2, dim=1)
        predictions = top_indices[:, 0]

        if include_loss:
            losses = F.cross_entropy(
                logits,
                labels,
                reduction="none",
            )
        else:
            losses = torch.zeros_like(labels, dtype=torch.float32)

        batch_size = images.size(0)

        labels_cpu = labels.cpu()
        predictions_cpu = predictions.cpu()
        probabilities_cpu = probabilities.cpu()
        top_probs_cpu = top_probs.cpu()
        top_indices_cpu = top_indices.cpu()
        losses_cpu = losses.cpu()
        logits_cpu = logits.cpu()

        for i in range(batch_size):
            sample_index = global_index + i

            true_idx = int(labels_cpu[i].item())
            pred_idx = int(predictions_cpu[i].item())

            top1_idx = int(top_indices_cpu[i, 0].item())
            top2_idx = int(top_indices_cpu[i, 1].item())

            top1_probability = float(top_probs_cpu[i, 0].item())
            top2_probability = float(top_probs_cpu[i, 1].item())
            margin = top1_probability - top2_probability

            row: dict[str, Any] = {
                "sample_index": sample_index,
                "image_path": get_image_path_from_dataset(dataset, sample_index),
                "true_index": true_idx,
                "predicted_index": pred_idx,
                "true_label": class_names[true_idx],
                "predicted_label": class_names[pred_idx],
                "is_correct": true_idx == pred_idx,
                "loss": float(losses_cpu[i].item()),
                "top1_label": class_names[top1_idx],
                "top1_probability": top1_probability,
                "top2_label": class_names[top2_idx],
                "top2_probability": top2_probability,
                "margin": margin,
                "max_logit": float(logits_cpu[i].max().item()),
                "min_logit": float(logits_cpu[i].min().item()),
            }

            for class_idx, class_name in enumerate(class_names):
                safe_class_name = _safe_name(class_name)
                row[f"prob_{safe_class_name}"] = float(
                    probabilities_cpu[i, class_idx].item()
                )

            rows.append(row)

        global_index += batch_size

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)

    return df


def add_error_type_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add an error_type column.

    Correct samples get:
        CORRECT

    Wrong samples get values like:
        MONOCYTE_as_NEUTROPHIL
    """

    df = df.copy()

    df["error_type"] = "CORRECT"

    wrong_mask = df["is_correct"] == False

    df.loc[wrong_mask, "error_type"] = (
        df.loc[wrong_mask, "true_label"].astype(str)
        + "_as_"
        + df.loc[wrong_mask, "predicted_label"].astype(str)
    )

    return df


def summarize_prediction_diagnostics(
    prediction_df: pd.DataFrame,
    output_dir: Optional[str | Path] = None,
    prefix: str = "prediction",
) -> dict[str, pd.DataFrame]:
    """
    Produce useful diagnostic tables from a prediction dataframe.

    Tables:
        1. confusion_table
        2. error_type_counts
        3. correctness_summary
        4. error_type_stats
        5. class_recall_table
    """

    df = add_error_type_column(prediction_df)

    confusion_table = pd.crosstab(
        df["true_label"],
        df["predicted_label"],
        margins=True,
    )

    wrong_df = df[df["is_correct"] == False].copy()

    error_type_counts = (
        wrong_df["error_type"]
        .value_counts()
        .rename_axis("error_type")
        .reset_index(name="count")
    )

    correctness_summary = (
        df.groupby("is_correct")
        .agg(
            count=("sample_index", "count"),
            mean_loss=("loss", "mean"),
            median_loss=("loss", "median"),
            max_loss=("loss", "max"),
            mean_top1_probability=("top1_probability", "mean"),
            mean_margin=("margin", "mean"),
            median_margin=("margin", "median"),
        )
        .reset_index()
    )

    if len(wrong_df) > 0:
        error_type_stats = (
            wrong_df.groupby("error_type")
            .agg(
                count=("sample_index", "count"),
                mean_loss=("loss", "mean"),
                median_loss=("loss", "median"),
                max_loss=("loss", "max"),
                mean_top1_probability=("top1_probability", "mean"),
                mean_margin=("margin", "mean"),
                median_margin=("margin", "median"),
            )
            .sort_values("count", ascending=False)
            .reset_index()
        )
    else:
        error_type_stats = pd.DataFrame()

    class_recall_table = (
        df.groupby("true_label")
        .agg(
            total=("sample_index", "count"),
            correct=("is_correct", "sum"),
            mean_loss=("loss", "mean"),
            mean_top1_probability=("top1_probability", "mean"),
            mean_margin=("margin", "mean"),
        )
        .reset_index()
    )

    class_recall_table["recall"] = (
        class_recall_table["correct"] / class_recall_table["total"]
    )

    tables = {
        "confusion_table": confusion_table,
        "error_type_counts": error_type_counts,
        "correctness_summary": correctness_summary,
        "error_type_stats": error_type_stats,
        "class_recall_table": class_recall_table,
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for table_name, table_df in tables.items():
            table_df.to_csv(output_dir / f"{prefix}_{table_name}.csv", index=True)

    return tables


def get_highest_loss_samples(
    prediction_df: pd.DataFrame,
    top_k: int = 20,
    only_wrong: bool = False,
) -> pd.DataFrame:
    """
    Return samples with highest per-sample loss.

    These are important for diagnosing loss spikes.
    """

    df = prediction_df.copy()

    if only_wrong:
        df = df[df["is_correct"] == False]

    return df.sort_values("loss", ascending=False).head(top_k)


def get_lowest_margin_samples(
    prediction_df: pd.DataFrame,
    top_k: int = 20,
    only_wrong: bool = False,
) -> pd.DataFrame:
    """
    Return samples with the smallest top1-top2 margin.

    These are the most uncertain predictions.
    """

    df = prediction_df.copy()

    if only_wrong:
        df = df[df["is_correct"] == False]

    return df.sort_values("margin", ascending=True).head(top_k)


# ---------------------------------------------------------------------
# Export image diagnostics
# ---------------------------------------------------------------------

def export_selected_images(
    df: pd.DataFrame,
    output_dir: str | Path,
    max_images: int = 50,
    group_by_error_type: bool = True,
) -> pd.DataFrame:
    """
    Copy selected images into diagnostic folders.

    If group_by_error_type=True, folders will be:
        MONOCYTE_as_NEUTROPHIL/
        EOSINOPHIL_as_NEUTROPHIL/
        etc.

    The dataframe should contain:
        image_path
        sample_index
        true_label
        predicted_label
        top1_probability
        margin
        loss
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = add_error_type_column(df)

    copied_rows = []

    if group_by_error_type:
        groups = df.groupby("error_type")
    else:
        groups = [("selected_images", df)]

    for group_name, group_df in groups:
        group_dir = output_dir / _safe_name(group_name)
        group_dir.mkdir(parents=True, exist_ok=True)

        group_df = group_df.head(max_images)

        for rank, (_, row) in enumerate(group_df.iterrows(), start=1):
            src_path = Path(row["image_path"])

            if not src_path.exists():
                continue

            suffix = src_path.suffix if src_path.suffix else ".png"

            dst_name = (
                f"{rank:03d}_"
                f"idx{int(row['sample_index']):06d}_"
                f"true_{_safe_name(row['true_label'])}_"
                f"pred_{_safe_name(row['predicted_label'])}_"
                f"p{float(row['top1_probability']):.3f}_"
                f"m{float(row['margin']):.3f}_"
                f"loss{float(row['loss']):.3f}"
                f"{suffix}"
            )

            dst_path = group_dir / dst_name
            shutil.copy2(src_path, dst_path)

            copied_row = row.to_dict()
            copied_row["copied_to"] = str(dst_path)
            copied_rows.append(copied_row)

    copied_df = pd.DataFrame(copied_rows)

    if not copied_df.empty:
        copied_df.to_csv(output_dir / "export_report.csv", index=False)

    return copied_df


def export_misclassified_images(
    prediction_df: pd.DataFrame,
    output_dir: str | Path,
    max_per_error_type: int = 50,
    sort_by: str = "margin",
    ascending: bool = True,
) -> pd.DataFrame:
    """
    Export misclassified images grouped by error type.

    Examples:
        MONOCYTE_as_NEUTROPHIL/
        EOSINOPHIL_as_NEUTROPHIL/

    sort_by="margin", ascending=True:
        exports the most uncertain wrong predictions first.

    sort_by="margin", ascending=False:
        exports confidently wrong predictions first.

    sort_by="loss", ascending=False:
        exports the highest-loss wrong predictions first.
    """

    df = add_error_type_column(prediction_df)

    wrong_df = df[df["is_correct"] == False].copy()

    if wrong_df.empty:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        return pd.DataFrame()

    wrong_df = (
        wrong_df
        .sort_values(["error_type", sort_by], ascending=[True, ascending])
        .groupby("error_type")
        .head(max_per_error_type)
        .reset_index(drop=True)
    )

    return export_selected_images(
        df=wrong_df,
        output_dir=output_dir,
        max_images=max_per_error_type,
        group_by_error_type=True,
    )


# ---------------------------------------------------------------------
# Dataset shift diagnostics
# ---------------------------------------------------------------------

def calculate_classwise_rgb_stats(
    root_dir: str | Path,
    split_name: str,
    image_size: int = 128,
    batch_size: int = 64,
    num_workers: int = 0,
) -> pd.DataFrame:
    """
    Calculate class-wise RGB mean and std for a split directory.

    Expected input:
        root_dir/
            EOSINOPHIL/
            LYMPHOCYTE/
            MONOCYTE/
            NEUTROPHIL/

    Pixel values are calculated after:
        Resize(image_size, image_size)
        ToTensor()

    So RGB values are in [0, 1].
    """

    root_dir = Path(root_dir).expanduser().resolve()

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    dataset = datasets.ImageFolder(
        root=str(root_dir),
        transform=transform,
        is_valid_file=lambda path: is_supported_image_file(path),
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    num_classes = len(dataset.classes)

    image_count = torch.zeros(num_classes, dtype=torch.long)
    pixel_count = torch.zeros(num_classes, dtype=torch.float64)
    channel_sum = torch.zeros(num_classes, 3, dtype=torch.float64)
    channel_squared_sum = torch.zeros(num_classes, 3, dtype=torch.float64)

    for images, labels in tqdm(dataloader, desc=f"RGB stats: {split_name}"):
        images = images.double()

        _, _, height, width = images.shape
        pixels_per_image = height * width

        for class_idx_tensor in labels.unique():
            class_idx = int(class_idx_tensor.item())
            mask = labels == class_idx
            class_images = images[mask]

            num_images = class_images.size(0)

            image_count[class_idx] += num_images
            pixel_count[class_idx] += num_images * pixels_per_image

            channel_sum[class_idx] += class_images.sum(dim=(0, 2, 3))
            channel_squared_sum[class_idx] += (class_images ** 2).sum(dim=(0, 2, 3))

    mean = channel_sum / pixel_count.unsqueeze(1)
    variance = channel_squared_sum / pixel_count.unsqueeze(1) - mean ** 2
    std = torch.sqrt(torch.clamp(variance, min=0.0))

    rows = []

    for class_idx, class_name in enumerate(dataset.classes):
        rows.append(
            {
                "split": split_name,
                "class_name": class_name,
                "num_images": int(image_count[class_idx].item()),
                "mean_R": float(mean[class_idx, 0].item()),
                "mean_G": float(mean[class_idx, 1].item()),
                "mean_B": float(mean[class_idx, 2].item()),
                "std_R": float(std[class_idx, 0].item()),
                "std_G": float(std[class_idx, 1].item()),
                "std_B": float(std[class_idx, 2].item()),
            }
        )

    return pd.DataFrame(rows)


def calculate_image_size_summary(
    root_dir: str | Path,
    split_name: str,
) -> pd.DataFrame:
    """
    Calculate original image width/height statistics per class.
    """

    root_dir = Path(root_dir).expanduser().resolve()

    dataset = datasets.ImageFolder(
        root=str(root_dir),
        is_valid_file=lambda path: is_supported_image_file(path),
    )

    rows = []

    for image_path, label_idx in tqdm(dataset.samples, desc=f"Image sizes: {split_name}"):
        image_path = Path(image_path)
        class_name = dataset.classes[label_idx]

        try:
            with Image.open(image_path) as image:
                width, height = image.size

            rows.append(
                {
                    "split": split_name,
                    "class_name": class_name,
                    "image_path": str(image_path),
                    "width": width,
                    "height": height,
                    "aspect_ratio": width / height,
                }
            )

        except Exception:
            continue

    df = pd.DataFrame(rows)

    summary = (
        df.groupby(["split", "class_name"])
        .agg(
            num_images=("image_path", "count"),
            width_min=("width", "min"),
            width_mean=("width", "mean"),
            width_max=("width", "max"),
            height_min=("height", "min"),
            height_mean=("height", "mean"),
            height_max=("height", "max"),
            aspect_ratio_mean=("aspect_ratio", "mean"),
        )
        .reset_index()
    )

    return summary


def compare_rgb_stats(
    train_rgb_stats: pd.DataFrame,
    test_rgb_stats: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare TRAIN and TEST RGB statistics class by class.

    This helps detect color / illumination distribution shift.
    """

    train_df = train_rgb_stats.copy()
    test_df = test_rgb_stats.copy()

    train_df = train_df.add_prefix("train_")
    test_df = test_df.add_prefix("test_")

    merged = train_df.merge(
        test_df,
        left_on="train_class_name",
        right_on="test_class_name",
        how="inner",
    )

    merged["class_name"] = merged["train_class_name"]

    for channel in ["R", "G", "B"]:
        merged[f"mean_{channel}_diff_test_minus_train"] = (
            merged[f"test_mean_{channel}"] - merged[f"train_mean_{channel}"]
        )

        merged[f"std_{channel}_diff_test_minus_train"] = (
            merged[f"test_std_{channel}"] - merged[f"train_std_{channel}"]
        )

    columns = [
        "class_name",
        "train_num_images",
        "test_num_images",
        "mean_R_diff_test_minus_train",
        "mean_G_diff_test_minus_train",
        "mean_B_diff_test_minus_train",
        "std_R_diff_test_minus_train",
        "std_G_diff_test_minus_train",
        "std_B_diff_test_minus_train",
    ]

    return merged[columns]