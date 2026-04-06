from __future__ import annotations

import math

import torch
from torch import nn


class FourierPositionalEncoding(nn.Module):
    """Standard Fourier positional encoding for body-frame 3D query points."""

    def __init__(self, num_frequencies: int = 6, include_input: bool = True):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        freq_bands = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32) * math.pi
        self.register_buffer("freq_bands", freq_bands)
        self.output_dim = 3 * (1 + 2 * num_frequencies) if include_input else 3 * 2 * num_frequencies

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Encode `[B, N, 3]` points into Fourier features."""

        expanded = points.unsqueeze(-1) * self.freq_bands
        sin_embed = torch.sin(expanded)
        cos_embed = torch.cos(expanded)
        encoded = torch.cat([sin_embed, cos_embed], dim=-1).flatten(start_dim=-2)
        if self.include_input:
            encoded = torch.cat([points, encoded], dim=-1)
        return encoded

