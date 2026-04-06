from __future__ import annotations

import math

import torch
from torch import nn


class Sine(nn.Module):
    """SIREN-style sine activation with configurable frequency."""

    def __init__(self, w0: float = 1.0) -> None:
        super().__init__()
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * x)


class QueryMLP(nn.Module):
    """Conditional residual MLP mapping `concat(PE(points), latent)` to field heads."""

    def __init__(
        self,
        point_feature_dim: int,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 5,
        d_max: float = 2.0,
        activation: str = "sin",
        residual_mode: str = "full",
        sine_w0: float = 20.0,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        if num_layers < 2:
            raise ValueError("QueryMLP needs at least two layers.")
        self.d_max = d_max
        self.residual_mode = residual_mode
        self.point_feature_dim = point_feature_dim
        self.latent_dim = latent_dim

        if activation == "sin":
            self.activation = Sine(sine_w0)
        elif activation == "softplus":
            self.activation = nn.Softplus()
        elif activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        else:
            raise ValueError(f"Unsupported query activation: {activation}")

        input_dim = point_feature_dim + latent_dim
        residual_dim = 0
        if residual_mode == "full":
            residual_dim = input_dim
        elif residual_mode == "state":
            residual_dim = point_feature_dim
        elif residual_mode == "latent":
            residual_dim = latent_dim
        elif residual_mode == "none":
            residual_dim = 0
        else:
            raise ValueError(f"Unsupported residual mode: {residual_mode}")

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        residual_insert_idx = max(1, num_layers // 2) - 1
        last_dim = hidden_dim
        for layer_idx in range(num_layers - 2):
            if residual_dim > 0 and layer_idx == residual_insert_idx:
                last_dim += residual_dim
            self.hidden_layers.append(nn.Linear(last_dim, hidden_dim))
            self.dropouts.append(nn.Dropout(dropout_rate) if dropout_rate > 0.0 else nn.Identity())
            last_dim = hidden_dim

        self.distance_head = nn.Linear(last_dim, 1)
        self.support_head = nn.Linear(last_dim, 1)
        self.residual_insert_idx = residual_insert_idx

        if activation == "sin":
            self._init_linear_layers_for_sine(sine_w0)

    def _init_linear_layers_for_sine(self, w0: float) -> None:
        """Match the author-style sine initialization used with SIREN-like activations."""

        for module in self.modules():
            if isinstance(module, nn.Linear):
                num_input = module.weight.size(-1)
                bound = math.sqrt(6.0 / float(num_input)) / float(w0)
                nn.init.uniform_(module.weight, -bound, bound)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, latent: torch.Tensor, point_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `[B, N, 1]` clearance and support predictions."""

        expanded_latent = latent.unsqueeze(1).expand(-1, point_features.shape[1], -1)
        fused = torch.cat([point_features, expanded_latent], dim=-1)
        flat = fused.reshape(-1, fused.shape[-1])
        hidden = self.activation(self.input_layer(flat))

        if self.residual_mode == "full":
            residual = flat
        elif self.residual_mode == "state":
            residual = flat[:, : self.point_feature_dim]
        elif self.residual_mode == "latent":
            residual = flat[:, self.point_feature_dim :]
        else:
            residual = None

        for layer_idx, (layer, dropout) in enumerate(zip(self.hidden_layers, self.dropouts)):
            if residual is not None and layer_idx == self.residual_insert_idx:
                hidden = torch.cat([hidden, residual], dim=-1)
            hidden = self.activation(layer(hidden))
            hidden = dropout(hidden)

        pred_distance = self.distance_head(hidden).reshape(point_features.shape[0], point_features.shape[1], 1)
        pred_support = self.support_head(hidden).reshape(point_features.shape[0], point_features.shape[1], 1)
        return torch.sigmoid(pred_distance) * self.d_max, torch.sigmoid(pred_support)
