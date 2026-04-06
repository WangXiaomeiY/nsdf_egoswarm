from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.datasets.field_dataset import FieldDataset, field_collate_fn
from src.models.baselines import ConstantDistanceBaseline, OccupancyRiskBaseline
from src.models.neural_field import build_model_from_config
from src.planner_adapter.obstacle_cost import ModelDistanceFieldProvider
from src.utils.io import ensure_dir, load_checkpoint, load_yaml, resolve_device, save_json, set_seed


def _build_provider(
    model_type: str,
    config: dict[str, Any],
    checkpoint_path: str | None,
    device: torch.device,
):
    data_cfg = config["data"]
    hfov_rad = math.radians(float(data_cfg["hfov_deg"]))
    vfov_rad = math.radians(float(data_cfg["vfov_deg"]))
    d_max = float(data_cfg["d_max"])

    if model_type == "neural":
        if checkpoint_path is None:
            raise ValueError("Neural evaluation needs a checkpoint.")
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        model = build_model_from_config(checkpoint.get("config", config)).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        return ModelDistanceFieldProvider(model)
    if model_type == "constant":
        return ConstantDistanceBaseline(value=d_max * 0.5)
    if model_type == "occupancy":
        return OccupancyRiskBaseline(hfov_rad=hfov_rad, vfov_rad=vfov_rad, d_max=d_max)
    raise ValueError(f"Unsupported model type: {model_type}")


def evaluate_offline(
    config: dict[str, Any],
    model_type: str = "neural",
    checkpoint_path: str | None = None,
) -> dict[str, float]:
    """Evaluate a provider on the offline validation set."""

    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device"))
    output_dir = ensure_dir(config["output_dir"])
    provider = _build_provider(model_type, config, checkpoint_path, device)

    loader = DataLoader(
        FieldDataset(config["data"]["eval_dir"]),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=field_collate_fn,
    )

    eval_cfg = config["eval"]
    near_threshold = float(eval_cfg["near_surface_threshold"])
    collision_threshold = float(eval_cfg["collision_threshold"])

    total_abs_error = 0.0
    total_count = 0
    near_abs_error = 0.0
    near_count = 0
    correct_collision = 0
    collision_count = 0
    grad_norms: list[torch.Tensor] = []
    grad_cosines: list[torch.Tensor] = []
    near_grad_cosines: list[torch.Tensor] = []
    high_support_grad_cosines: list[torch.Tensor] = []
    near_high_support_grad_cosines: list[torch.Tensor] = []
    support_correct = 0
    support_known_count = 0
    support_true_positive = 0
    support_pred_positive = 0
    support_positive = 0
    support_threshold = float(eval_cfg.get("support_threshold", 0.5))

    for batch in loader:
        obs = batch["obs"].to(device)
        points = batch["query_points"].to(device)
        target_distance = batch["target_distance"].to(device)
        valid_mask = batch["valid_mask"].to(device).bool()
        target_grad = batch["target_grad"].to(device)
        has_target_grad = batch["has_target_grad"].to(device).bool()
        target_support = batch.get("target_support")
        known_mask = batch.get("known_mask")
        if target_support is not None:
            target_support = batch["target_support"].to(device)
        if known_mask is not None:
            known_mask = batch["known_mask"].to(device).bool()

        with torch.enable_grad():
            pred_distance, pred_grad, pred_support = provider.query_distance_grad_support(obs, points)

        abs_error = (pred_distance - target_distance).abs()
        total_abs_error += float(abs_error[valid_mask].sum().item())
        total_count += int(valid_mask.sum().item())

        near_mask = valid_mask & (target_distance <= near_threshold)
        near_abs_error += float(abs_error[near_mask].sum().item())
        near_count += int(near_mask.sum().item())

        pred_collision = pred_distance <= collision_threshold
        true_collision = target_distance <= collision_threshold
        correct_collision += int((pred_collision[valid_mask] == true_collision[valid_mask]).sum().item())
        collision_count += int(valid_mask.sum().item())

        grad_norms.append(torch.linalg.norm(pred_grad, dim=-1).detach().cpu())

        cosine_mask = valid_mask.expand_as(has_target_grad) & has_target_grad
        if torch.any(cosine_mask):
            cosine = torch.nn.functional.cosine_similarity(pred_grad, target_grad, dim=-1, eps=1.0e-6)
            cosine_mask_flat = cosine_mask.squeeze(-1)
            grad_cosines.append(cosine[cosine_mask_flat].detach().cpu())

            near_grad_mask = cosine_mask_flat & (target_distance.squeeze(-1) <= near_threshold)
            if torch.any(near_grad_mask):
                near_grad_cosines.append(cosine[near_grad_mask].detach().cpu())

            if target_support is not None and known_mask is not None:
                high_support_mask = cosine_mask_flat & known_mask.squeeze(-1) & (target_support.squeeze(-1) >= support_threshold)
                if torch.any(high_support_mask):
                    high_support_grad_cosines.append(cosine[high_support_mask].detach().cpu())
                near_high_support_mask = high_support_mask & (target_distance.squeeze(-1) <= near_threshold)
                if torch.any(near_high_support_mask):
                    near_high_support_grad_cosines.append(cosine[near_high_support_mask].detach().cpu())

        if target_support is not None and known_mask is not None:
            pred_support_binary = pred_support >= support_threshold
            target_support_binary = target_support >= 0.5
            support_correct += int((pred_support_binary[known_mask] == target_support_binary[known_mask]).sum().item())
            support_known_count += int(known_mask.sum().item())
            support_true_positive += int((pred_support_binary[known_mask] & target_support_binary[known_mask]).sum().item())
            support_pred_positive += int(pred_support_binary[known_mask].sum().item())
            support_positive += int(target_support_binary[known_mask].sum().item())

    grad_norm_values = torch.cat(grad_norms) if grad_norms else torch.zeros(1)
    metrics = {
        "overall_mae": total_abs_error / max(total_count, 1),
        "near_obstacle_mae": near_abs_error / max(near_count, 1),
        "collision_classification_accuracy": correct_collision / max(collision_count, 1),
        "gradient_norm_mean": float(grad_norm_values.mean().item()),
        "gradient_norm_std": float(grad_norm_values.std(unbiased=False).item()),
    }
    if grad_cosines:
        cosine_values = torch.cat(grad_cosines)
        metrics["gradient_cosine_similarity"] = float(cosine_values.mean().item())
    if near_grad_cosines:
        metrics["near_obstacle_gradient_cosine_similarity"] = float(torch.cat(near_grad_cosines).mean().item())
    if high_support_grad_cosines:
        metrics["high_support_gradient_cosine_similarity"] = float(torch.cat(high_support_grad_cosines).mean().item())
    if near_high_support_grad_cosines:
        metrics["near_high_support_gradient_cosine_similarity"] = float(
            torch.cat(near_high_support_grad_cosines).mean().item()
        )
    if support_known_count > 0:
        metrics["support_accuracy"] = support_correct / max(support_known_count, 1)
        metrics["support_precision"] = support_true_positive / max(support_pred_positive, 1)
        metrics["support_recall"] = support_true_positive / max(support_positive, 1)

    save_json(metrics, output_dir / f"offline_metrics_{model_type}.json")
    print(metrics)
    return metrics


def main() -> None:
    """CLI entrypoint for offline evaluation."""

    parser = argparse.ArgumentParser(description="Evaluate CNDF checkpoints or baselines offline.")
    parser.add_argument("--config", default="configs/eval.yaml", help="Path to the YAML config file.")
    parser.add_argument(
        "--model-type",
        default="neural",
        choices=("neural", "constant", "occupancy"),
        help="Which predictor to evaluate.",
    )
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path for the neural model.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    checkpoint_path = args.checkpoint or config.get("checkpoint")
    evaluate_offline(config, model_type=args.model_type, checkpoint_path=checkpoint_path)


if __name__ == "__main__":
    main()
