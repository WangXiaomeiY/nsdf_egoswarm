from __future__ import annotations

import argparse
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from src.datasets.field_dataset import FieldDataset, field_collate_fn
from src.models.vae import RangeImageVAE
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


def _vae_reconstruction_loss(
    target: torch.Tensor,
    recon: torch.Tensor,
    d_max: float,
    near_range_weight: float,
    under_estimate_weight: float,
) -> torch.Tensor:
    valid = torch.isfinite(target) & (target > 0.0)
    if not torch.any(valid):
        return target.new_tensor(0.0)

    mse = (recon - target).square()
    normalized_range = (target / max(d_max, 1.0e-6)).clamp(0.0, 1.0)
    near_weight = 1.0 + near_range_weight * (1.0 - normalized_range)
    bias_weight = torch.where(recon < target, torch.full_like(mse, under_estimate_weight), torch.ones_like(mse))
    weighted = mse * near_weight * bias_weight
    return weighted[valid].mean()


def _kld_loss(mean: torch.Tensor, logvar: torch.Tensor, beta: float) -> torch.Tensor:
    kld = -0.5 * (1.0 + logvar - mean.square() - logvar.exp()).sum(dim=1).mean()
    return beta * kld


def train(config: dict[str, Any]) -> dict[str, list[dict[str, float]]]:
    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device"))
    output_dir = ensure_dir(config["output_dir"])

    data_cfg = config["data"]
    train_cfg = config["train"]
    loss_cfg = config["loss"]

    train_loader = _make_loader(
        data_cfg["train_dir"],
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(train_cfg["num_workers"]),
        shuffle=True,
    )
    val_loader = _make_loader(
        data_cfg["val_dir"],
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(train_cfg["num_workers"]),
        shuffle=False,
    )

    model = RangeImageVAE(
        latent_dim=int(config["model"]["latent_dim"]),
        image_height=int(data_cfg["image_height"]),
        image_width=int(data_cfg["image_width"]),
        dropout_rate=float(config["model"].get("encoder_dropout_rate", 0.1)),
        use_batchnorm=bool(config["model"].get("encoder_batchnorm", True)),
    ).to(device)

    print(
        "starting vae training "
        f"device={device} "
        f"train_samples={len(train_loader.dataset)} "
        f"val_samples={len(val_loader.dataset)} "
        f"image={int(data_cfg['image_height'])}x{int(data_cfg['image_width'])} "
        f"batch_size={int(train_cfg['batch_size'])} "
        f"output_dir={output_dir}",
        flush=True,
    )

    resume_checkpoint = str(train_cfg.get("resume_checkpoint", "")).strip()
    if resume_checkpoint:
        checkpoint = load_checkpoint(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(train_cfg["max_epochs"]),
        eta_min=float(train_cfg.get("lr_min", train_cfg["lr"]) or train_cfg["lr"]),
    )

    history: dict[str, list[dict[str, float]]] = {"train": [], "val": []}
    best_val = float("inf")
    start_epoch = 0

    max_epochs = int(train_cfg["max_epochs"])
    beta_target = float(loss_cfg["beta_kld"])
    warmup_epochs = max(1, int(loss_cfg.get("beta_warmup_epochs", 1)))

    if resume_checkpoint:
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint.get("history", history)
        best_val = min((entry["total"] for entry in history.get("val", []) if "total" in entry), default=best_val)
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(f"resumed vae training from={resume_checkpoint} start_epoch={start_epoch}", flush=True)

    for epoch in range(start_epoch, max_epochs):
        beta = beta_target * min(1.0, float(epoch + 1) / float(warmup_epochs))
        for split, loader in (("train", train_loader), ("val", val_loader)):
            is_train = split == "train"
            model.train(mode=is_train)
            totals = {"reconstruction_loss": 0.0, "kld_loss": 0.0, "total": 0.0}
            num_batches = 0

            for batch in loader:
                obs = batch["obs"].to(device)
                if is_train:
                    optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(is_train):
                    recon, mean, logvar = model(obs)
                    recon_loss = _vae_reconstruction_loss(
                        target=obs,
                        recon=recon,
                        d_max=float(data_cfg["d_max"]),
                        near_range_weight=float(loss_cfg.get("near_range_weight", 2.0)),
                        under_estimate_weight=float(loss_cfg.get("under_estimate_weight", 0.5)),
                    )
                    kld_loss = _kld_loss(mean, logvar, beta=beta)
                    total = recon_loss + kld_loss
                    if is_train:
                        total.backward()
                        clip_grad_norm_(model.parameters(), max_norm=float(train_cfg["grad_clip_norm"]))
                        optimizer.step()

                totals["reconstruction_loss"] += float(recon_loss.detach().item())
                totals["kld_loss"] += float(kld_loss.detach().item())
                totals["total"] += float(total.detach().item())
                num_batches += 1

            metrics = {key: value / max(num_batches, 1) for key, value in totals.items()}
            metrics["beta"] = beta
            history[split].append(metrics)

        scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "train_metrics": history["train"][-1],
            "val_metrics": history["val"][-1],
            "history": history,
        }
        save_checkpoint(checkpoint, output_dir / "last.pt")
        save_json(history, output_dir / "history.json")
        if history["val"][-1]["total"] < best_val:
            best_val = history["val"][-1]["total"]
            save_checkpoint(checkpoint, output_dir / "best.pt")

        print(
            f"epoch={epoch:03d} "
            f"train_total={history['train'][-1]['total']:.4f} "
            f"val_total={history['val'][-1]['total']:.4f} "
            f"beta={beta:.4f}",
            flush=True,
        )

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the range-image VAE used by the neural distance field.")
    parser.add_argument("--config", default="configs/train_vae.yaml", help="Path to the YAML config file.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    train(config)


if __name__ == "__main__":
    main()
