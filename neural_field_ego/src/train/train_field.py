from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from src.datasets.field_dataset import FieldDataset, field_collate_fn
from src.losses.field_losses import compute_field_losses
from src.models.neural_field import build_model_from_config
from src.train.validate_field import validate_epoch
from src.utils.io import ensure_dir, load_checkpoint, load_yaml, resolve_device, save_checkpoint, save_json, set_seed


def _make_loader(path: str, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    dataset = FieldDataset(path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=field_collate_fn,
    )


def _set_module_trainable(module: torch.nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


def _load_pretrained_encoder(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> None:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    encoder_state = {
        key.split("encoder.", 1)[1]: value
        for key, value in state_dict.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        print(f"warning: no encoder.* keys found in pretrained checkpoint: {checkpoint_path}", flush=True)
        return
    missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    print(
        "loaded pretrained encoder "
        f"from={checkpoint_path} "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )


def _load_pretrained_model(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> None:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        "loaded pretrained field model "
        f"from={checkpoint_path} "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )


def _resolve_best_metric(metrics: dict[str, float], metric_name: str) -> float:
    if metric_name in metrics:
        return float(metrics[metric_name])
    return float(metrics["total"])


def train(config: dict[str, Any]) -> dict[str, list[dict[str, float]]]:
    """Train the neural field on the configured dataset."""

    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device"))
    output_dir = ensure_dir(config["output_dir"])

    train_cfg = config["train"]
    loss_cfg = config["loss"]
    train_loader = _make_loader(
        config["data"]["train_dir"],
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(train_cfg["num_workers"]),
        shuffle=True,
    )
    val_loader = _make_loader(
        config["data"]["val_dir"],
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(train_cfg["num_workers"]),
        shuffle=False,
    )

    model = build_model_from_config(config).to(device)
    print(
        "starting field training "
        f"device={device} "
        f"train_samples={len(train_loader.dataset)} "
        f"val_samples={len(val_loader.dataset)} "
        f"image={int(config['data']['image_height'])}x{int(config['data']['image_width'])} "
        f"batch_size={int(train_cfg['batch_size'])} "
        f"output_dir={output_dir}",
        flush=True,
    )
    resume_checkpoint = str(train_cfg.get("resume_checkpoint", "")).strip()
    pretrained_field_checkpoint = str(train_cfg.get("pretrained_field_checkpoint", "")).strip()
    pretrained_encoder_checkpoint = str(train_cfg.get("pretrained_encoder_checkpoint", "")).strip()
    if resume_checkpoint and pretrained_field_checkpoint:
        print(
            f"resume_checkpoint is set; ignoring pretrained_field_checkpoint={pretrained_field_checkpoint}",
            flush=True,
        )
    elif pretrained_field_checkpoint:
        _load_pretrained_model(model, pretrained_field_checkpoint, device)
    elif pretrained_encoder_checkpoint:
        _load_pretrained_encoder(model, pretrained_encoder_checkpoint, device)

    encoder_params = list(model.encoder.parameters())
    head_params = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("encoder.")
    ]
    base_lr = float(train_cfg["lr"])
    encoder_lr_scale = float(train_cfg.get("encoder_lr_scale", 1.0))
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": base_lr * encoder_lr_scale},
            {"params": head_params, "lr": base_lr},
        ],
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(train_cfg["max_epochs"]),
        eta_min=float(train_cfg.get("lr_min", train_cfg["lr"]) or train_cfg["lr"]),
    )

    history: dict[str, list[dict[str, float]]] = {"train": [], "val": []}
    best_metric_name = str(train_cfg.get("best_metric", "total")).strip() or "total"
    best_metric_mode = str(train_cfg.get("best_metric_mode", "min")).strip().lower()
    if best_metric_mode not in {"min", "max"}:
        raise ValueError(f"Unsupported best_metric_mode: {best_metric_mode}")
    best_metric_value = float("inf") if best_metric_mode == "min" else float("-inf")
    start_epoch = 0

    if resume_checkpoint:
        checkpoint = load_checkpoint(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint.get("history", history)
        previous_metrics = [
            _resolve_best_metric(entry, best_metric_name)
            for entry in history.get("val", [])
            if best_metric_name in entry or "total" in entry
        ]
        if previous_metrics:
            if best_metric_mode == "min":
                best_metric_value = min(previous_metrics)
            else:
                best_metric_value = max(previous_metrics)
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(f"resumed field training from={resume_checkpoint} start_epoch={start_epoch}", flush=True)

    freeze_encoder_epochs = max(0, int(train_cfg.get("freeze_encoder_epochs", 0)))
    encoder_was_trainable: bool | None = None

    for epoch in range(start_epoch, int(train_cfg["max_epochs"])):
        encoder_is_trainable = epoch >= freeze_encoder_epochs
        if encoder_is_trainable != encoder_was_trainable:
            _set_module_trainable(model.encoder, encoder_is_trainable)
            print(
                f"epoch={epoch:03d} encoder_trainable={int(encoder_is_trainable)} "
                f"encoder_lr={optimizer.param_groups[0]['lr']:.6f} head_lr={optimizer.param_groups[1]['lr']:.6f}"
            , flush=True)
            encoder_was_trainable = encoder_is_trainable

        model.train()
        running: dict[str, float] = defaultdict(float)
        num_batches = 0

        for batch in train_loader:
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

            optimizer.zero_grad(set_to_none=True)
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
            losses["total"].backward()
            clip_grad_norm_(model.parameters(), max_norm=float(train_cfg["grad_clip_norm"]))
            optimizer.step()

            for key, value in losses.items():
                running[key] += float(value.detach().item())
            num_batches += 1

        train_metrics = {key: value / max(num_batches, 1) for key, value in running.items()}
        val_metrics = validate_epoch(model, val_loader, device, loss_cfg)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "history": history,
        }
        save_checkpoint(checkpoint, output_dir / "last.pt")
        save_json(history, output_dir / "history.json")

        current_best_metric = _resolve_best_metric(val_metrics, best_metric_name)
        improved = (
            current_best_metric < best_metric_value
            if best_metric_mode == "min"
            else current_best_metric > best_metric_value
        )
        if improved:
            best_metric_value = current_best_metric
            save_checkpoint(checkpoint, output_dir / "best.pt")

        print(
            f"epoch={epoch:03d} "
            f"train_total={train_metrics['total']:.4f} "
            f"val_total={val_metrics['total']:.4f} "
            f"distance={val_metrics['distance_loss']:.4f} "
            f"grad={val_metrics['gradient_cosine_loss']:.4f} "
            f"grad_nhs={val_metrics.get('gradient_near_high_support_loss', 0.0):.4f} "
            f"support={val_metrics['support_bce_loss']:.4f} "
            f"best_metric={best_metric_name}:{current_best_metric:.4f}",
            flush=True,
        )

    return history


def main() -> None:
    """CLI entrypoint for CNDF training."""

    parser = argparse.ArgumentParser(description="Train the conditional neural distance field.")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to the YAML config file.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    train(config)


if __name__ == "__main__":
    main()
