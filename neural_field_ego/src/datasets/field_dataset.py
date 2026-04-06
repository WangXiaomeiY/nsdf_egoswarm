from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


SampleDict = dict[str, Any]


def _to_tensor(value: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert numpy arrays or tensors to float tensors."""

    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def _load_sample(path: Path) -> SampleDict:
    """Load a `.pt` or `.npz` sample."""

    if path.suffix == ".pt":
        loaded = torch.load(path, map_location="cpu")
        if not isinstance(loaded, dict):
            raise TypeError(f"Expected dict sample in {path}, got {type(loaded)!r}")
        return loaded
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as loaded:
            return {key: loaded[key] for key in loaded.files}
    raise ValueError(f"Unsupported sample format: {path.suffix}")


def _normalize_sample(sample: SampleDict) -> SampleDict:
    """Normalize sample contents into the expected tensor shapes."""

    obs = _to_tensor(sample["obs"])
    if obs.ndim == 2:
        obs = obs.unsqueeze(0)

    query_points = _to_tensor(sample["query_points"])
    target_distance = _to_tensor(sample["target_distance"])
    valid_mask = _to_tensor(sample["valid_mask"])

    if target_distance.ndim == 1:
        target_distance = target_distance.unsqueeze(-1)
    if valid_mask.ndim == 1:
        valid_mask = valid_mask.unsqueeze(-1)

    target_grad = sample.get("target_grad")
    if target_grad is not None:
        target_grad = _to_tensor(target_grad)
    has_target_grad = sample.get("has_target_grad")
    if has_target_grad is not None:
        has_target_grad = torch.as_tensor(has_target_grad, dtype=torch.bool)
        if has_target_grad.ndim == 1:
            has_target_grad = has_target_grad.unsqueeze(-1)
    target_support = sample.get("target_support")
    if target_support is not None:
        target_support = _to_tensor(target_support)
        if target_support.ndim == 1:
            target_support = target_support.unsqueeze(-1)
    known_mask = sample.get("known_mask")
    if known_mask is not None:
        known_mask = torch.as_tensor(known_mask, dtype=torch.bool)
        if known_mask.ndim == 1:
            known_mask = known_mask.unsqueeze(-1)

    return {
        "obs": obs,
        "query_points": query_points,
        "target_distance": target_distance,
        "valid_mask": valid_mask,
        "target_grad": target_grad,
        "has_target_grad": has_target_grad,
        "target_support": target_support,
        "known_mask": known_mask,
    }


class FieldDataset(Dataset[SampleDict]):
    """Dataset for conditional neural distance field samples stored on disk."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.root}")
        self.files = sorted(
            path for path in self.root.iterdir() if path.suffix in {".pt", ".npz"}
        )
        if not self.files:
            raise FileNotFoundError(f"No `.pt` or `.npz` samples found in: {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> SampleDict:
        return _normalize_sample(_load_sample(self.files[index]))


def field_collate_fn(batch: list[SampleDict]) -> SampleDict:
    """Collate samples and gracefully handle missing target gradients."""

    stacked: SampleDict = {
        "obs": torch.stack([item["obs"] for item in batch], dim=0),
        "query_points": torch.stack([item["query_points"] for item in batch], dim=0),
        "target_distance": torch.stack([item["target_distance"] for item in batch], dim=0),
        "valid_mask": torch.stack([item["valid_mask"] for item in batch], dim=0),
    }

    grads = []
    has_grad = []
    for item in batch:
        if item["target_grad"] is None:
            grads.append(torch.zeros_like(item["query_points"]))
            has_grad.append(torch.zeros(item["query_points"].shape[0], 1, dtype=torch.bool))
        else:
            grads.append(item["target_grad"])
            if item.get("has_target_grad") is not None:
                has_grad.append(item["has_target_grad"].to(dtype=torch.bool))
            else:
                has_grad.append(torch.ones(item["query_points"].shape[0], 1, dtype=torch.bool))

    stacked["target_grad"] = torch.stack(grads, dim=0)
    stacked["has_target_grad"] = torch.stack(has_grad, dim=0)

    supports = []
    known_masks = []
    for item in batch:
        if item.get("target_support") is None:
            supports.append(torch.zeros(item["query_points"].shape[0], 1, dtype=torch.float32))
        else:
            supports.append(item["target_support"])

        if item.get("known_mask") is None:
            known_masks.append(torch.zeros(item["query_points"].shape[0], 1, dtype=torch.bool))
        else:
            known_masks.append(item["known_mask"].to(dtype=torch.bool))

    stacked["target_support"] = torch.stack(supports, dim=0)
    stacked["known_mask"] = torch.stack(known_masks, dim=0)
    return stacked
