from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.models.encoder import ObservationEncoder
from src.models.positional_encoding import FourierPositionalEncoding
from src.models.query_mlp import QueryMLP


class LegacyObservationEncoder(nn.Module):
    """Legacy shallow CNN encoder kept for old field checkpoints."""

    def __init__(self, latent_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, latent_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.features(obs).flatten(start_dim=1)
        return self.proj(features)


class LegacyQueryMLP(nn.Module):
    """Legacy point-query MLP without explicit support output."""

    def __init__(
        self,
        point_feature_dim: int,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 5,
        d_max: float = 2.0,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("LegacyQueryMLP needs at least two layers.")
        input_dim = point_feature_dim + latent_dim
        layers: list[nn.Module] = []
        last_dim = input_dim
        for _layer_idx in range(num_layers - 1):
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            last_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.output = nn.Linear(hidden_dim, 1)
        self.d_max = d_max

    def forward(self, latent: torch.Tensor, point_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expanded_latent = latent.unsqueeze(1).expand(-1, point_features.shape[1], -1)
        fused = torch.cat([point_features, expanded_latent], dim=-1)
        hidden = self.backbone(fused.reshape(-1, fused.shape[-1]))
        pred_distance = self.output(hidden).reshape(point_features.shape[0], point_features.shape[1], 1)
        pred_support = torch.ones_like(pred_distance)
        return torch.sigmoid(pred_distance) * self.d_max, pred_support


class LegacyNeuralDistanceField(nn.Module):
    """Checkpoint-compatible legacy field model returning support=1 everywhere."""

    def __init__(
        self,
        latent_dim: int = 128,
        pe_num_frequencies: int = 6,
        hidden_dim: int = 256,
        num_layers: int = 5,
        d_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.d_max = d_max
        self.encoder = LegacyObservationEncoder(latent_dim=latent_dim)
        self.positional_encoding = FourierPositionalEncoding(num_frequencies=pe_num_frequencies)
        self.query_network = LegacyQueryMLP(
            point_feature_dim=self.positional_encoding.output_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            d_max=d_max,
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def query(self, z: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded_points = self.positional_encoding(points)
        return self.query_network(z, encoded_points)

    def query_with_grad(
        self,
        z: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        points_with_grad = points.clone().detach().requires_grad_(True)
        distances, supports = self.query(z, points_with_grad)
        grads = torch.autograd.grad(
            distances.sum(),
            points_with_grad,
            retain_graph=True,
            create_graph=True,
        )[0]
        return distances, grads, supports

    def query_distance_grad_support(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(obs)
        return self.query_with_grad(z, points)

    def query_distance_and_grad(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distances, grads, _supports = self.query_distance_grad_support(obs, points)
        return distances, grads

    def forward(self, obs: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.query(self.encode(obs), points)


class NeuralDistanceField(nn.Module):
    """Conditional neural distance field with support-aware outputs."""

    def __init__(
        self,
        latent_dim: int = 128,
        pe_num_frequencies: int = 6,
        hidden_dim: int = 256,
        num_layers: int = 5,
        d_max: float = 2.0,
        encoder_dropout_rate: float = 0.1,
        encoder_batchnorm: bool = True,
        query_activation: str = "sin",
        query_residual_mode: str = "full",
        query_sine_w0: float = 20.0,
        query_dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_max = d_max
        self.encoder = ObservationEncoder(
            latent_dim=latent_dim,
            dropout_rate=encoder_dropout_rate,
            use_batchnorm=encoder_batchnorm,
        )
        self.positional_encoding = FourierPositionalEncoding(num_frequencies=pe_num_frequencies)
        self.query_network = QueryMLP(
            point_feature_dim=self.positional_encoding.output_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            d_max=d_max,
            activation=query_activation,
            residual_mode=query_residual_mode,
            sine_w0=query_sine_w0,
            dropout_rate=query_dropout_rate,
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 1, H, W]` observations into latent vectors `[B, 128]`."""

        return self.encoder(obs)

    def query(self, z: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Query clearance and support for body-frame points `[B, N, 3]`."""

        encoded_points = self.positional_encoding(points)
        return self.query_network(z, encoded_points)

    def query_with_grad(
        self,
        z: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query distance, support, and autograd distance gradients."""

        points_with_grad = points.clone().detach().requires_grad_(True)
        distances, supports = self.query(z, points_with_grad)
        grads = torch.autograd.grad(
            distances.sum(),
            points_with_grad,
            retain_graph=True,
            create_graph=True,
        )[0]
        return distances, grads, supports

    def query_distance_grad_support(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convenience wrapper exposing distance, gradient, and support."""

        z = self.encode(obs)
        return self.query_with_grad(z, points)

    def query_distance_and_grad(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compatibility helper returning distance and gradient only."""

        distances, grads, _supports = self.query_distance_grad_support(obs, points)
        return distances, grads

    def forward(self, obs: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return distance/support predictions for batched observations and query points."""

        return self.query(self.encode(obs), points)


def build_model_from_config(config: dict[str, Any]) -> NeuralDistanceField:
    """Construct the main neural field model from a config dictionary."""

    model_cfg = config["model"]
    data_cfg = config["data"]
    return NeuralDistanceField(
        latent_dim=int(model_cfg["latent_dim"]),
        pe_num_frequencies=int(model_cfg.get("pe_num_frequencies", 6)),
        hidden_dim=int(model_cfg.get("mlp_hidden_dim", 256)),
        num_layers=int(model_cfg.get("mlp_num_layers", 5)),
        d_max=float(data_cfg["d_max"]),
        encoder_dropout_rate=float(model_cfg.get("encoder_dropout_rate", 0.1)),
        encoder_batchnorm=bool(model_cfg.get("encoder_batchnorm", True)),
        query_activation=str(model_cfg.get("query_activation", "sin")),
        query_residual_mode=str(model_cfg.get("query_residual_mode", "full")),
        query_sine_w0=float(model_cfg.get("query_sine_w0", 20.0)),
        query_dropout_rate=float(model_cfg.get("query_dropout_rate", 0.0)),
    )


def is_legacy_checkpoint_state_dict(state_dict: dict[str, torch.Tensor]) -> bool:
    """Return whether a checkpoint matches the pre-support legacy field layout."""

    return "encoder.proj.weight" in state_dict or "query_network.output.weight" in state_dict


def build_model_from_checkpoint(
    checkpoint: dict[str, Any],
    config: dict[str, Any],
) -> tuple[nn.Module, bool]:
    """Build and load either the current or legacy field model from a checkpoint."""

    state_dict = checkpoint["model_state_dict"]
    model_cfg = config["model"]
    data_cfg = config["data"]

    if is_legacy_checkpoint_state_dict(state_dict):
        model = LegacyNeuralDistanceField(
            latent_dim=int(model_cfg["latent_dim"]),
            pe_num_frequencies=int(model_cfg.get("pe_num_frequencies", 6)),
            hidden_dim=int(model_cfg.get("mlp_hidden_dim", 256)),
            num_layers=int(model_cfg.get("mlp_num_layers", 5)),
            d_max=float(data_cfg["d_max"]),
        )
        model.load_state_dict(state_dict)
        return model, True

    model = build_model_from_config(config)
    model.load_state_dict(state_dict)
    return model, False
