from __future__ import annotations

import torch
from torch import nn


class ResidualConvBlock(nn.Module):
    """A small ResNet-style block for range-image encoding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout_rate: float = 0.0,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        norm = nn.BatchNorm2d if use_batchnorm else lambda num_features: nn.Identity()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=not use_batchnorm)
        self.norm1 = norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=not use_batchnorm)
        self.norm2 = norm(out_channels)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.activation = nn.ELU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=not use_batchnorm),
                norm(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.dropout(out)
        out = out + residual
        return self.activation(out)


class ObservationEncoder(nn.Module):
    """ResNet-style encoder mapping a single range image to a latent vector."""

    def __init__(
        self,
        latent_dim: int = 128,
        dropout_rate: float = 0.1,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        norm = nn.BatchNorm2d if use_batchnorm else lambda num_features: nn.Identity()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=not use_batchnorm),
            norm(64),
            nn.ELU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ResidualConvBlock(64, 128, stride=2, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            ResidualConvBlock(128, 128, stride=1, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            ResidualConvBlock(128, 256, stride=2, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            ResidualConvBlock(256, 256, stride=1, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            ResidualConvBlock(256, 512, stride=2, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.mean_head = nn.Linear(512, latent_dim)
        self.logvar_head = nn.Linear(512, latent_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 1, H, W]` observations into the deterministic latent mean."""

        features = self.features(obs).flatten(start_dim=1)
        return self.mean_head(features)

    def mean_logvar(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Gaussian latent parameters for future VAE-style training."""

        features = self.features(obs).flatten(start_dim=1)
        return self.mean_head(features), self.logvar_head(features)
