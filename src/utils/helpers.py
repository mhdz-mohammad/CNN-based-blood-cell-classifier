"""
Mohammad Bagher Mahdizadeh

src/utils/helpers.py

General helper methods used across training, evaluation, and notebooks.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # These settings improve reproducibility, but may slightly reduce speed.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    """
    Return CUDA device if available, otherwise CPU.
    """

    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    """
    Create a directory if it does not exist.
    """

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def count_trainable_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in a model.
    """

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def count_total_parameters(model: nn.Module) -> int:
    """
    Count all parameters in a model.
    """

    return sum(parameter.numel() for parameter in model.parameters())


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """
    Save dictionary as JSON.
    """

    path = Path(path)
    ensure_dir(path.parent)

    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def load_json(path: str | Path) -> Dict[str, Any]:
    """
    Load JSON file as dictionary.
    """

    path = Path(path)

    with open(path, "r") as file:
        return json.load(file)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
    best_val_loss: Optional[float] = None,
    history: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None
) -> None:
    """
    Save model checkpoint.

    The checkpoint contains the model state and optionally optimizer,
    scheduler, epoch, best validation loss, and training history.
    """

    path = Path(path)
    ensure_dir(path.parent)

    checkpoint = {
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    if epoch is not None:
        checkpoint["epoch"] = epoch

    if best_val_loss is not None:
        checkpoint["best_val_loss"] = best_val_loss

    if history is not None:
        checkpoint["history"] = history

    if extra is not None:
        checkpoint["extra"] = extra

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Load model checkpoint.

    Returns the full checkpoint dictionary.
    """

    path = Path(path)

    if device is None:
        device = get_device()

    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint


def history_to_rows(history: Dict[str, list]) -> list[Dict[str, Any]]:
    """
    Convert a history dictionary to a list of rows.

    Example input:
        {
            "train_loss": [1.2, 0.9],
            "val_loss": [1.1, 0.8],
        }

    Output:
        [
            {"epoch": 1, "train_loss": 1.2, "val_loss": 1.1},
            {"epoch": 2, "train_loss": 0.9, "val_loss": 0.8},
        ]
    """

    if not history:
        return []

    num_epochs = len(next(iter(history.values())))
    rows = []

    for epoch_idx in range(num_epochs):
        row = {"epoch": epoch_idx + 1}

        for key, values in history.items():
            row[key] = values[epoch_idx]

        rows.append(row)

    return rows