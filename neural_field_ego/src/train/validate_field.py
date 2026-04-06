from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.losses.field_losses import compute_field_losses


def validate_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, Any],
) -> dict[str, float]:
    """Run one validation epoch and aggregate the loss dictionary."""

    model.eval()
    totals: dict[str, float] = defaultdict(float)
    num_batches = 0

    for batch in data_loader:
        obs = batch["obs"].to(device)
        points = batch["query_points"].to(device)
        target_distance = batch["target_distance"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        target_grad = batch["target_grad"].to(device)
        has_target_grad = batch["has_target_grad"].to(device)
        target_support = batch.get("target_support")
        if target_support is not None:
            target_support = target_support.to(device)
        known_mask = batch.get("known_mask")
        if known_mask is not None:
            known_mask = known_mask.to(device)

        with torch.enable_grad():
            latent = model.encode(obs)
            pred_distance, pred_grad, pred_support = model.query_with_grad(latent, points)
            losses = compute_field_losses(
                pred_distance=pred_distance,
                pred_grad=pred_grad,
                pred_support=pred_support,
                target_distance=target_distance,
                valid_mask=valid_mask,
                target_grad=target_grad,
                has_target_grad=has_target_grad,
                target_support=target_support,
                known_mask=known_mask,
                lambda_d=float(loss_cfg.get("lambda_d", 1.0)),
                lambda_e=float(loss_cfg.get("lambda_e", 0.1)),
                lambda_g=float(loss_cfg.get("lambda_g", 0.0)),
                lambda_s=float(loss_cfg.get("lambda_s", 0.0)),
                near_surface_weight=float(loss_cfg.get("near_surface_weight", 1.0)),
                near_surface_threshold=float(loss_cfg.get("near_surface_threshold", 0.25)),
                gradient_near_surface_weight=float(loss_cfg.get("gradient_near_surface_weight", 1.0)),
                gradient_near_surface_threshold=float(loss_cfg.get("gradient_near_surface_threshold", loss_cfg.get("near_surface_threshold", 0.25))),
                gradient_high_support_weight=float(loss_cfg.get("gradient_high_support_weight", 1.0)),
                gradient_high_support_threshold=float(loss_cfg.get("gradient_high_support_threshold", 0.5)),
                gradient_near_high_support_weight=float(loss_cfg.get("gradient_near_high_support_weight", 1.0)),
                lambda_g_near_surface=float(loss_cfg.get("lambda_g_near_surface", 0.0)),
                lambda_g_high_support=float(loss_cfg.get("lambda_g_high_support", 0.0)),
                lambda_g_near_high_support=float(loss_cfg.get("lambda_g_near_high_support", 0.0)),
            )

        for key, value in losses.items():
            totals[key] += float(value.detach().item())
        num_batches += 1

    if num_batches == 0:
        return {
            key: 0.0
            for key in (
                "distance_loss",
                "eikonal_loss",
                "gradient_cosine_loss",
                "gradient_near_surface_loss",
                "gradient_high_support_loss",
                "gradient_near_high_support_loss",
                "support_bce_loss",
                "total",
            )
        }
    return {key: value / num_batches for key, value in totals.items()}
