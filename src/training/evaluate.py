"""
Mohammad Bagher Mahdizadeh

src/training/evaluate.py

Evaluation utilities for trained Models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    auc
)

from tqdm.auto import tqdm

from src.utils.helpers import get_device, ensure_dir

@dataclass
class RocAucResult:

    fpr: Dict
    tpr: Dict
    roc_auc: Dict
    y_true_bin: np.ndarray
    y_prob: np.ndarray

@dataclass
class EvaluationResult:

    loss: Optional[float]
    accuracy: float
    confusion_matrix: np.ndarray
    classification_report_text: str
    classification_report_dict: Dict
    roc_auc_result: Optional[RocAucResult] = None


def compute_multiclass_roc_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> RocAucResult:
    """
    Compute one-vs-rest ROC curves and AUC for multiclass classification.
    """
    num_classes = len(class_names)
    class_indices = list(range(num_classes))

    y_true_bin = label_binarize(
        y_true,
        classes=class_indices,
    )

    fpr = {}
    tpr = {}
    roc_auc = {}

    for class_idx in class_indices:
        fpr[class_idx], tpr[class_idx], _ = roc_curve(
            y_true_bin[:, class_idx],
            y_prob[:, class_idx],
        )

        roc_auc[class_idx] = auc(
            fpr[class_idx],
            tpr[class_idx],
        )

    roc_auc["macro"] = roc_auc_score(
        y_true_bin,
        y_prob,
        average="macro",
        multi_class="ovr",
    )

    roc_auc["weighted"] = roc_auc_score(
        y_true_bin,
        y_prob,
        average="weighted",
        multi_class="ovr",
    )

    return RocAucResult(
        fpr=fpr,
        tpr=tpr,
        roc_auc=roc_auc,
        y_true_bin=y_true_bin,
        y_prob=y_prob,
    )

def plot_multiclass_roc_curve(
    roc_result: RocAucResult,
    class_names: Sequence[str],
    title: str = "Multiclass ROC Curve",
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Plot one-vs-rest ROC curve for each class.
    """

    fig, ax = plt.subplots(figsize=(8, 6))

    for class_idx, class_name in enumerate(class_names):
        ax.plot(
            roc_result.fpr[class_idx],
            roc_result.tpr[class_idx],
            label=f"{class_name} AUC = {roc_result.roc_auc[class_idx]:.4f}",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True)

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        ensure_dir(save_path.parent)
        plt.savefig(save_path, dpi=150)

    plt.show()


@torch.no_grad()
def predict(
    model: nn.Module,
    data_loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate predictions for a DataLoader.

    Returns
    -------
    y_true:
        True labels.

    y_pred:
        Predicted labels.

    y_prob:
        Softmax probabilities.
    """

    if device is None:
        device = get_device()

    model = model.to(device)
    model.eval()

    all_labels: List[int] = []
    all_predictions: List[int] = []
    all_probabilities: List[np.ndarray] = []

    for images, labels in tqdm(data_loader, desc="Predicting", leave=False):
        images = images.to(device, non_blocking=True)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        predictions = probabilities.argmax(dim=1)

        all_labels.extend(labels.cpu().numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())
        all_probabilities.extend(probabilities.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_prob = np.array(all_probabilities)

    return y_true, y_pred, y_prob


@torch.no_grad()
def evaluate_loss_and_accuracy(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: Optional[torch.device] = None,
) -> Tuple[float, float]:
    """
    Compute loss and accuracy for a DataLoader.
    """

    if device is None:
        device = get_device()

    model = model.to(device)
    model.eval()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0

    for images, labels in tqdm(data_loader, desc="Evaluating", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        running_correct += (predictions == labels).sum().item()
        total_samples += batch_size

    average_loss = running_loss / total_samples
    accuracy = running_correct / total_samples

    return average_loss, accuracy


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    class_names: Sequence[str],
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> EvaluationResult:
    """
    Evaluate a trained classifier.

    This computes:
        - loss
        - accuracy
        - confusion matrix
        - precision/recall/F1 classification report
    """

    if device is None:
        device = get_device()

    loss = None

    if criterion is not None:
        loss, _ = evaluate_loss_and_accuracy(
            model=model,
            data_loader=data_loader,
            criterion=criterion,
            device=device,
        )

    y_true, y_pred, y_prob = predict(
        model=model,
        data_loader=data_loader,
        device=device,
    )

    acc = accuracy_score(y_true, y_pred)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
    )

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    roc_auc_result = compute_multiclass_roc_auc(
        y_true=y_true,
        y_prob=y_prob,
        class_names=class_names,
    )

    return EvaluationResult(
        loss=loss,
        accuracy=acc,
        confusion_matrix=cm,
        classification_report_text=report_text,
        classification_report_dict=report_dict,
        roc_auc_result=roc_auc_result,
    )


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    normalize: bool = False,
    title: str = "Confusion Matrix",
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Plot confusion matrix using matplotlib.

    If normalize=True, values are converted to row-wise percentages.
    """

    matrix = cm.astype(float)

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix),
            where=row_sums != 0,
        )

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(matrix)

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))

    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)

    fig.colorbar(image, ax=ax)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if normalize:
                text = f"{matrix[i, j]:.2f}"
            else:
                text = str(int(matrix[i, j]))

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
            )

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        ensure_dir(save_path.parent)
        plt.savefig(save_path, dpi=150)

    plt.show()


def get_misclassified_indices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """
    Return indices of misclassified samples.
    """

    return np.where(y_true != y_pred)[0]


def print_evaluation_result(result: EvaluationResult) -> None:
    """
    Print evaluation result in a readable format.
    """

    if result.loss is not None:
        print(f"Loss: {result.loss:.4f}")

    print(f"Accuracy: {result.accuracy:.4f}")
    print()
    print(result.classification_report_text)