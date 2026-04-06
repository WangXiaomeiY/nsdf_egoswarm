from __future__ import annotations

import torch
import torch.nn.functional as F


def _safe_zero(reference: torch.Tensor) -> torch.Tensor:
    return reference.new_tensor(0.0)


def _masked_weighted_mean(
    values: torch.Tensor,
    valid_mask: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = valid_mask.to(dtype=values.dtype)
    if weights is None:
        weights = torch.ones_like(values)
    weights = weights * mask
    denom = weights.sum()
    if denom <= 0:
        return _safe_zero(values)
    return (values * weights).sum() / denom


def distance_loss(
    pred_distance: torch.Tensor,
    target_distance: torch.Tensor,
    valid_mask: torch.Tensor,
    near_surface_weight: float = 1.0,
    near_surface_threshold: float = 0.25,
) -> torch.Tensor:
    """SmoothL1 regression loss with optional near-obstacle upweighting."""

    raw = F.smooth_l1_loss(pred_distance, target_distance, reduction="none")
    near_weights = torch.where(
        target_distance <= near_surface_threshold,
        torch.full_like(raw, near_surface_weight),
        torch.ones_like(raw),
    )
    return _masked_weighted_mean(raw, valid_mask, near_weights)


def eikonal_loss(pred_grad: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Eikonal regularizer enforcing gradient norm close to one."""

    grad_norm = torch.linalg.norm(pred_grad, dim=-1, keepdim=True)
    raw = (grad_norm - 1.0).square()
    return _masked_weighted_mean(raw, valid_mask)


def gradient_cosine_loss(
    pred_grad: torch.Tensor,
    target_grad: torch.Tensor,
    valid_mask: torch.Tensor,
    has_target_grad: torch.Tensor | None = None,
    target_distance: torch.Tensor | None = None,
    target_support: torch.Tensor | None = None,
    known_mask: torch.Tensor | None = None,
    near_surface_weight: float = 1.0,
    near_surface_threshold: float = 0.25,
    high_support_weight: float = 1.0,
    high_support_threshold: float = 0.5,
    near_high_support_weight: float = 1.0,
    extra_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cosine-direction loss between predicted and target field gradients."""

    if has_target_grad is None:
        has_target_grad = torch.ones_like(valid_mask, dtype=torch.bool)
    use_mask = valid_mask.bool() & has_target_grad.bool()
    if extra_mask is not None:
        use_mask = use_mask & extra_mask.bool()
    if not torch.any(use_mask):
        return _safe_zero(pred_grad)
    cosine = F.cosine_similarity(pred_grad, target_grad, dim=-1, eps=1.0e-6).unsqueeze(-1)
    raw = 1.0 - cosine

    weights = torch.ones_like(raw)
    if target_distance is not None and near_surface_weight != 1.0:
        weights = torch.where(
            target_distance <= near_surface_threshold,
            weights * near_surface_weight,
            weights,
        )
    if target_support is not None and known_mask is not None and high_support_weight != 1.0:
        high_support_mask = known_mask.bool() & (target_support >= high_support_threshold)
        weights = torch.where(high_support_mask, weights * high_support_weight, weights)
    if (
        target_distance is not None
        and target_support is not None
        and known_mask is not None
        and near_high_support_weight != 1.0
    ):
        near_high_support_mask = (
            (target_distance <= near_surface_threshold)
            & known_mask.bool()
            & (target_support >= high_support_threshold)
        )
        weights = torch.where(
            near_high_support_mask,
            weights * near_high_support_weight,
            weights,
        )
    return _masked_weighted_mean(raw, use_mask, weights)


def support_bce_loss(
    pred_support: torch.Tensor,
    target_support: torch.Tensor,
    known_mask: torch.Tensor,
) -> torch.Tensor:
    """Binary support loss evaluated only where the support label is known."""

    raw = F.binary_cross_entropy(pred_support, target_support, reduction="none")
    return _masked_weighted_mean(raw, known_mask)


def compute_field_losses(
    pred_distance: torch.Tensor,
    pred_grad: torch.Tensor,
    target_distance: torch.Tensor,
    valid_mask: torch.Tensor,
    target_grad: torch.Tensor | None = None,
    has_target_grad: torch.Tensor | None = None,
    pred_support: torch.Tensor | None = None,
    target_support: torch.Tensor | None = None,
    known_mask: torch.Tensor | None = None,
    lambda_d: float = 1.0,
    lambda_e: float = 0.1,
    lambda_g: float = 0.0,
    lambda_s: float = 0.0,
    near_surface_weight: float = 1.0,
    near_surface_threshold: float = 0.25,
    gradient_near_surface_weight: float = 1.0,
    gradient_near_surface_threshold: float = 0.25,
    gradient_high_support_weight: float = 1.0,
    gradient_high_support_threshold: float = 0.5,
    gradient_near_high_support_weight: float = 1.0,
    lambda_g_near_surface: float = 0.0,
    lambda_g_high_support: float = 0.0,
    lambda_g_near_high_support: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute the main supervised loss dictionary for CNDF training."""

    losses = {
        "distance_loss": distance_loss(
            pred_distance,
            target_distance,
            valid_mask,
            near_surface_weight=near_surface_weight,
            near_surface_threshold=near_surface_threshold,
        ),
        "eikonal_loss": eikonal_loss(pred_grad, valid_mask),
    }
    if target_grad is not None:
        losses["gradient_cosine_loss"] = gradient_cosine_loss(
            pred_grad,
            target_grad,
            valid_mask,
            has_target_grad=has_target_grad,
            target_distance=target_distance,
            target_support=target_support,
            known_mask=known_mask,
            near_surface_weight=gradient_near_surface_weight,
            near_surface_threshold=gradient_near_surface_threshold,
            high_support_weight=gradient_high_support_weight,
            high_support_threshold=gradient_high_support_threshold,
            near_high_support_weight=gradient_near_high_support_weight,
        )
    else:
        losses["gradient_cosine_loss"] = _safe_zero(pred_distance)

    if target_grad is not None and target_distance is not None:
        losses["gradient_near_surface_loss"] = gradient_cosine_loss(
            pred_grad,
            target_grad,
            valid_mask,
            has_target_grad=has_target_grad,
            extra_mask=target_distance <= gradient_near_surface_threshold,
        )
    else:
        losses["gradient_near_surface_loss"] = _safe_zero(pred_distance)

    if target_grad is not None and target_support is not None and known_mask is not None:
        high_support_mask = known_mask.bool() & (target_support >= gradient_high_support_threshold)
        losses["gradient_high_support_loss"] = gradient_cosine_loss(
            pred_grad,
            target_grad,
            valid_mask,
            has_target_grad=has_target_grad,
            extra_mask=high_support_mask,
        )
    else:
        losses["gradient_high_support_loss"] = _safe_zero(pred_distance)

    if (
        target_grad is not None
        and target_distance is not None
        and target_support is not None
        and known_mask is not None
    ):
        near_high_support_mask = (
            (target_distance <= gradient_near_surface_threshold)
            & known_mask.bool()
            & (target_support >= gradient_high_support_threshold)
        )
        losses["gradient_near_high_support_loss"] = gradient_cosine_loss(
            pred_grad,
            target_grad,
            valid_mask,
            has_target_grad=has_target_grad,
            extra_mask=near_high_support_mask,
        )
    else:
        losses["gradient_near_high_support_loss"] = _safe_zero(pred_distance)

    if pred_support is not None and target_support is not None and known_mask is not None:
        losses["support_bce_loss"] = support_bce_loss(
            pred_support,
            target_support,
            known_mask,
        )
    else:
        losses["support_bce_loss"] = _safe_zero(pred_distance)

    losses["total"] = (
        lambda_d * losses["distance_loss"]
        + lambda_e * losses["eikonal_loss"]
        + lambda_g * losses["gradient_cosine_loss"]
        + lambda_g_near_surface * losses["gradient_near_surface_loss"]
        + lambda_g_high_support * losses["gradient_high_support_loss"]
        + lambda_g_near_high_support * losses["gradient_near_high_support_loss"]
        + lambda_s * losses["support_bce_loss"]
    )
    return losses
