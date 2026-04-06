from __future__ import annotations

from typing import Protocol

import torch


class DistanceFieldProvider(Protocol):
    """Abstract obstacle field query provider used by higher-level planner code."""

    def query_distance_grad_support(
        self,
        obs: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return clearance, clearance gradients, and support for query points."""
