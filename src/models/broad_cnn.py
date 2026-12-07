"""
Mohammad Bagher Mahdizadeh

src/models/broad_cnn.py

Broad CNN model for Phase 2 of the blood-cell classification project.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .basic_cnn import (
ConvBlock,
count_trainable_parameters
)


class BroadCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        in_channels: int = 3,
        image_size: int = 128,
        filters: Sequence[int] = (32, 64, 128),
        classifier_hidden_dim: int = 128,
        dropout: float = 0.5,
        use_batch_norm: bool = True,
        adaptive_avg_pool: bool = True,
        adaptive_avg_pool_size: int = 1,
    ) -> None:
        super().__init__()

        if len(filters) == 0:
            raise ValueError("filters must contain at least one value.")

        if adaptive_avg_pool_size < 1:
            raise ValueError("adaptive_avg_pool_size must be >= 1.")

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

        if adaptive_avg_pool:
            self.global_pool = nn.AdaptiveAvgPool2d(
                output_size=(adaptive_avg_pool_size, adaptive_avg_pool_size)
            )
        else:
            self.global_pool = nn.Identity()

        first_layer_dim = self._get_classifier_input_dim(
            image_size=image_size,
            in_channels=in_channels,
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(first_layer_dim, classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def _get_classifier_input_dim(
        self,
        image_size: int,
        in_channels: int,
    ) -> int:
        with torch.no_grad():
            dummy_input = torch.zeros(1, in_channels, image_size, image_size)
            x = self.features(dummy_input)
            x = self.global_pool(x)
            x = torch.flatten(x, start_dim=1)
            return x.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def create_broad_cnn(
    num_classes: int = 4,
    image_size: int = 128,
    dropout: float = 0.5,
    filters: Sequence[int] = (32, 64, 128),
    adaptive_avg_pool: bool = True,
    adaptive_avg_pool_size: int = 1,
) -> BroadCNN:
    return BroadCNN(
        num_classes=num_classes,
        image_size=image_size,
        filters=filters,
        dropout=dropout,
        adaptive_avg_pool=adaptive_avg_pool,
        adaptive_avg_pool_size=adaptive_avg_pool_size,
    )

if __name__ == "__main__":
    model = BroadCNN(num_classes=4)

    dummy_input = torch.randn(8, 3, 128, 128)
    dummy_output = model(dummy_input)

    print(model)
    print("Input shape: ", dummy_input.shape)
    print("Output shape:", dummy_output.shape)
    print("Trainable parameters:", count_trainable_parameters(model))