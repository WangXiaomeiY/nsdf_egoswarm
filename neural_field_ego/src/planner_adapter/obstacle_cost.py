from __future__ import annotations

from dataclasses import dataclass

import torch

from src.interfaces.distance_field_provider import DistanceFieldProvider
from src.models.neural_field import NeuralDistanceField
from src.utils.geometry import analytic_sphere_distance_and_grad


class ModelDistanceFieldProvider:
    """Distance-field provider wrapper around the learned neural model."""

    def __init__(self, model: NeuralDistanceField):
        self.model = model.eval()

    def query_distance_grad_support(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.query_distance_grad_support(obs, points)


class AnalyticSphereFieldProvider:
    """Ground-truth analytical provider for toy demos and regression tests."""

    def __init__(self, sphere_centers: torch.Tensor, sphere_radii: torch.Tensor, d_max: float):
        self.sphere_centers = sphere_centers
        self.sphere_radii = sphere_radii
        self.d_max = d_max

    def query_distance_grad_support(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del obs
        distances, grads = analytic_sphere_distance_and_grad(points, self.sphere_centers, self.sphere_radii, self.d_max)
        supports = torch.ones_like(distances)
        return distances, grads, supports


@dataclass
class ObstacleCostResult:
    """Outputs of the planner-side obstacle cost query."""

    cost: torch.Tensor
    distances: torch.Tensor
    gradients: torch.Tensor
    supports: torch.Tensor
    pointwise_penalties: torch.Tensor
    pointwise_gradients: torch.Tensor


class ObstacleCostAdapter:
    """Planner-side adapter that converts a differentiable field into obstacle penalties."""

    def __init__(self, provider: DistanceFieldProvider, safe_margin: float = 0.4):
        self.provider = provider
        self.safe_margin = safe_margin

    def evaluate(self, obs: torch.Tensor, traj_points: torch.Tensor) -> ObstacleCostResult:
        """Return pointwise penalties and gradients for `[B, K, 3]` trajectory points."""

        distances, gradients, supports = self.provider.query_distance_grad_support(obs, traj_points)
        slack = torch.relu(self.safe_margin - distances)
        penalties = slack.square()
        pointwise_gradients = -2.0 * slack * gradients
        cost = penalties.sum()
        return ObstacleCostResult(
            cost=cost,
            distances=distances,
            gradients=gradients,
            supports=supports,
            pointwise_penalties=penalties,
            pointwise_gradients=pointwise_gradients,
        )
