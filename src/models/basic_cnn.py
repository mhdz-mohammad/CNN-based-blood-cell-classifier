"""
Mohammad Bagher Mahdizadeh

src/models/basic_cnn.py

Basic CNN model for Phase 2 of the blood-cell classification project.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    basic convolutional block:

        Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_batch_norm: bool = True
    ) -> None:
        super().__init__()

        layers = [
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=not use_batch_norm,
            )
        ]

        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))

        layers.extend(
            [
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ]
        )

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BasicCNN(nn.Module):
    """
    Baseline CNN for 4-class blood-cell image classification.

    adaptive avg pooling is used in-order to make the model more flexible.

    Expected input shape:
        [batch_size, 3, height, width]

    Output shape:
        [batch_size, num_classes]
    """

    def __init__(
        self,
        num_classes: int = 4,
        in_channels: int = 3,
        filters: Sequence[int] = (32, 64, 128),
        classifier_hidden_dim: int = 128,
        dropout: float = 0.5,
        use_batch_norm: bool = True
    ) -> None:
        super().__init__()

        if len(filters) == 0:
            raise ValueError("filters must contain at least one value.")

        feature_layers = []

        current_channels = in_channels

        for out_channels in filters:
            feature_layers.append(
                ConvBlock(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    use_batch_norm=use_batch_norm,
                )
            )
            current_channels = out_channels

        self.features = nn.Sequential(*feature_layers)

        self.global_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(filters[-1], classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def create_basic_cnn(
    num_classes: int = 4,
    dropout: float = 0.5,
    filters: Sequence[int] = (32, 64, 128),
) -> BasicCNN:
    """
    Factory function for creating the baseline CNN.
    """

    return BasicCNN(
        num_classes=num_classes,
        filters=filters,
        dropout=dropout,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    """
    Count only trainable parameters.
    """

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def count_total_parameters(model: nn.Module) -> int:
    """
    Count all parameters.
    """

    return sum(parameter.numel() for parameter in model.parameters())


if __name__ == "__main__":
    model = BasicCNN(num_classes=4)

    dummy_input = torch.randn(8, 3, 128, 128)
    dummy_output = model(dummy_input)

    print(model)
    print("Input shape: ", dummy_input.shape)
    print("Output shape:", dummy_output.shape)
    print("Trainable parameters:", count_trainable_parameters(model))