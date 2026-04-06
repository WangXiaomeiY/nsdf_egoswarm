from __future__ import annotations

import math

import torch
from torch import nn

from src.models.encoder import ObservationEncoder, ResidualConvBlock


class ResidualDeconvBlock(nn.Module):
    """A lightweight residual decoder block for range-image reconstruction."""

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
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False) if stride > 1 else nn.Identity()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        self.norm1 = norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)
        self.norm2 = norm(out_channels)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.activation = nn.ELU(inplace=True)
        if stride > 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                self.upsample,
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=not use_batchnorm),
                norm(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.upsample(x)
        out = self.conv1(out)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.dropout(out)
        out = out + residual
        return self.activation(out)


class ObservationDecoder(nn.Module):
    """Decoder that reconstructs a single-channel range image from a latent code."""

    def __init__(
        self,
        latent_dim: int,
        image_height: int,
        image_width: int,
        dropout_rate: float = 0.1,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        base_height = max(4, math.ceil(image_height / 32))
        base_width = max(4, math.ceil(image_width / 32))
        self.base_height = base_height
        self.base_width = base_width
        self.image_height = image_height
        self.image_width = image_width

        self.proj = nn.Sequential(
            nn.Linear(latent_dim, 512 * base_height * base_width),
            nn.ELU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResidualDeconvBlock(512, 256, stride=2, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            ResidualDeconvBlock(256, 128, stride=2, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            ResidualDeconvBlock(128, 64, stride=2, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
            ResidualDeconvBlock(64, 32, stride=2, dropout_rate=dropout_rate, use_batchnorm=use_batchnorm),
        )
        self.output = nn.Conv2d(32, 1, kernel_size=3, padding=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self.proj(latent)
        hidden = hidden.view(latent.shape[0], 512, self.base_height, self.base_width)
        hidden = self.blocks(hidden)
        recon = self.output(hidden)
        recon = torch.nn.functional.interpolate(
            recon,
            size=(self.image_height, self.image_width),
            mode="bilinear",
            align_corners=False,
        )
        return recon


class RangeImageVAE(nn.Module):
    """VAE wrapper around the range-image encoder and decoder."""

    def __init__(
        self,
        latent_dim: int,
        image_height: int,
        image_width: int,
        dropout_rate: float = 0.1,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = ObservationEncoder(
            latent_dim=latent_dim,
            dropout_rate=dropout_rate,
            use_batchnorm=use_batchnorm,
        )
        self.decoder = ObservationDecoder(
            latent_dim=latent_dim,
            image_height=image_height,
            image_width=image_width,
            dropout_rate=dropout_rate,
            use_batchnorm=use_batchnorm,
        )

    @staticmethod
    def sample_latent(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encoder.mean_logvar(obs)
        latent = self.sample_latent(mean, logvar) if self.training else mean
        recon = self.decoder(latent)
        return recon, mean, logvar
