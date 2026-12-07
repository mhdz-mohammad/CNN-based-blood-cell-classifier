"""
Mohammad Bagher Mahdizadeh

src/training/train.py

Training utilities for Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from click import UsageError
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm.auto import tqdm

from src.utils.helpers import get_device, save_checkpoint


@dataclass
class TrainConfig:

    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    device: Optional[torch.device] = None

    use_amp: bool = True
    grad_clip: Optional[float] = None

    save_best: bool = True
    save_last: bool = True
    checkpoint_dir: str | Path = "saved_models"
    best_checkpoint_name: str = "basic_cnn_best.pt"
    last_checkpoint_name: str = "basic_cnn_last.pt"

    verbose: bool = True


def move_batch_to_device(
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Move a batch to the selected device.
    """

    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    return images, labels


def calculate_batch_accuracy(
    outputs: torch.Tensor,
    labels: torch.Tensor,
) -> int:
    """
    Return number of correct predictions in a batch.
    """

    predictions = outputs.argmax(dim=1)
    correct = (predictions == labels).sum().item()

    return int(correct)


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    use_amp: bool = True,
    grad_clip: Optional[float] = None
) -> Dict[str, float]:
    """
    Train model for one epoch.
    """

    model.train()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0

    progress_bar = tqdm(
        train_loader,
        desc="Training",
        leave=False
    )

    amp_enabled = use_amp and device.type == "cuda"
    if use_amp and device.type == "cpu":
        raise UsageError("can't use mixed precision when using cpu")

    for images, labels in progress_bar:
        images, labels = move_batch_to_device(images, labels, device)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=amp_enabled, device_type=device.type):
            outputs = model(images)
            outputs = model(images)
            loss = criterion(outputs, labels)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()

            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=grad_clip,
                )

            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()

            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=grad_clip
                )

            optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        running_correct += calculate_batch_accuracy(outputs, labels)
        total_samples += batch_size

        current_loss = running_loss / total_samples
        current_acc = running_correct / total_samples

        progress_bar.set_postfix(
            loss=f"{current_loss:.4f}",
            acc=f"{current_acc:.4f}",
        )

    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples

    return {
        "loss": epoch_loss,
        "accuracy": epoch_acc,
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate model on validation data for one epoch.
    """

    model.eval()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0

    progress_bar = tqdm(
        val_loader,
        desc="Validation",
        leave=False,
    )

    for images, labels in progress_bar:
        images, labels = move_batch_to_device(images, labels, device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        running_correct += calculate_batch_accuracy(outputs, labels)
        total_samples += batch_size

        current_loss = running_loss / total_samples
        current_acc = running_correct / total_samples

        progress_bar.set_postfix(
            loss=f"{current_loss:.4f}",
            acc=f"{current_acc:.4f}",
        )

    epoch_loss = running_loss / total_samples
    epoch_acc = running_correct / total_samples

    return {
        "loss": epoch_loss,
        "accuracy": epoch_acc,
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Optional[TrainConfig] = None,
    criterion: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None
) -> Dict[str, list]:
    """
    Complete training loop.

    Returns
    -------
    history: Dictionary containing train and validation loss/accuracy per epoch.
    """

    if config is None:
        config = TrainConfig()

    if config.device is None:
        device = get_device()
    else:
        device = config.device

    model = model.to(device)

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    if optimizer is None:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

    amp_enabled = config.use_amp and device.type == "cuda"
    if config.use_amp and device.type == "cpu":
        raise UsageError("can't use amp while using cpu")

    scaler = GradScaler(enabled=amp_enabled)

    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = checkpoint_dir / config.best_checkpoint_name
    last_checkpoint_path = checkpoint_dir / config.last_checkpoint_name

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")

    for epoch in range(config.epochs):
        epoch_number = epoch + 1

        if config.verbose:
            print(f"\nEpoch {epoch_number}/{config.epochs}")

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=config.use_amp,
            grad_clip=config.grad_clip,
        )

        val_metrics = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["learning_rate"].append(current_lr)

        if config.verbose:
            print(
                f"train_loss={train_metrics['loss']:.4f} "
                f"train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"lr={current_lr:.6f}"
            )

        is_best = val_metrics["loss"] < best_val_loss

        if is_best:
            best_val_loss = val_metrics["loss"]

            if config.save_best:
                save_checkpoint(
                    path=best_checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch_number,
                    best_val_loss=best_val_loss,
                    history=history,
                )

                if config.verbose:
                    print(f"Saved best checkpoint: {best_checkpoint_path}")

        if config.save_last:
            save_checkpoint(
                path=last_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch_number,
                best_val_loss=best_val_loss,
                history=history,
            )

    return history