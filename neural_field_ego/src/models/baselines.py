from __future__ import annotations

import torch

from src.utils.geometry import project_points_to_pixels


class ConstantDistanceBaseline:
    """Baseline that predicts the same clearance everywhere."""

    def __init__(self, value: float = 1.0):
        self.value = value

    def query_distance_grad_support(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distances = torch.full(
            (*points.shape[:-1], 1),
            fill_value=self.value,
            dtype=points.dtype,
            device=points.device,
        )
        grads = torch.zeros_like(points)
        supports = torch.ones_like(distances)
        return distances, grads, supports


class OccupancyRiskBaseline:
    """Occupancy-style baseline derived directly from a single range image."""

    def __init__(
        self,
        hfov_rad: float,
        vfov_rad: float,
        d_max: float,
        risk_band: float = 0.05,
    ):
        self.hfov_rad = hfov_rad
        self.vfov_rad = vfov_rad
        self.d_max = d_max
        self.risk_band = risk_band

    def query_distance_grad_support(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, height, width = obs.shape
        distances = []
        supports = []
        for batch_idx in range(batch_size):
            query = points[batch_idx]
            u, v, valid = project_points_to_pixels(query, height, width, self.hfov_rad, self.vfov_rad)
            sampled_depth = obs[batch_idx, 0, v, u]
            point_range = torch.linalg.norm(query, dim=-1)
            risky = valid & (point_range >= (sampled_depth - self.risk_band))
            distance = torch.where(
                risky,
                torch.zeros_like(point_range),
                    torch.full_like(point_range, self.d_max),
                )
            distances.append(distance.unsqueeze(-1))
            supports.append((valid & torch.isfinite(sampled_depth) & (sampled_depth > 0.0)).float().unsqueeze(-1))
        return torch.stack(distances, dim=0), torch.zeros_like(points), torch.stack(supports, dim=0)
