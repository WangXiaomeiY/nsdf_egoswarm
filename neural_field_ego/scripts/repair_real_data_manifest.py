#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_existing(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def infer_depth_flag(frame_data: dict[str, np.ndarray]) -> bool:
    if "has_depth" in frame_data:
        has_depth = frame_data["has_depth"]
        return bool(np.asarray(has_depth).reshape(-1)[0] > 0)
    if "obs" not in frame_data:
        return False
    obs = np.asarray(frame_data["obs"], dtype=np.float32)
    return bool(np.any(np.isfinite(obs) & (obs > 0.0)))


def repair_run(run_root: Path) -> Path:
    run_root = run_root.resolve()
    raw_dir = run_root / "raw"
    manifest_path = run_root / "manifest.json"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw dir missing: {raw_dir}")

    existing = load_existing(manifest_path)
    frame_paths = sorted(raw_dir.glob("frame_*.npz"))
    if not frame_paths:
        raise RuntimeError(f"no frames found under {raw_dir}")

    saved_frames = len(frame_paths)
    saved_with_depth = 0
    image_height = int(existing.get("image_height", 0) or 0)
    image_width = int(existing.get("image_width", 0) or 0)
    last_depth_valid_pixels = 0
    last_depth_max = 0.0

    for frame_path in frame_paths:
        with np.load(frame_path, allow_pickle=False) as frame_data:
            has_depth = infer_depth_flag(frame_data)
            if has_depth:
                saved_with_depth += 1

            if "obs" in frame_data:
                obs = np.asarray(frame_data["obs"], dtype=np.float32)
                if obs.ndim >= 3:
                    image_height = int(obs.shape[-2])
                    image_width = int(obs.shape[-1])
                valid = np.isfinite(obs) & (obs > 0.0)
                if valid.any():
                    last_depth_valid_pixels = int(valid.sum())
                    last_depth_max = float(obs[valid].max())

    manifest = dict(existing)
    manifest.update(
        {
            "run_name": run_root.name,
            "saved_frames": int(saved_frames),
            "max_frames": int(existing.get("max_frames", saved_frames) or saved_frames),
            "require_depth": bool(existing.get("require_depth", True)),
            "require_plan_success": bool(existing.get("require_plan_success", True)),
            "save_every_n_frames": int(existing.get("save_every_n_frames", 1) or 1),
            "image_height": int(image_height),
            "image_width": int(image_width),
            "saved_with_depth": int(saved_with_depth),
            "raw_dir": str(raw_dir),
            "last_depth_valid_pixels": int(last_depth_valid_pixels),
            "last_depth_max": float(last_depth_max),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair a real-depth manifest from the recorded raw frames.")
    parser.add_argument("run_root", help="Run root containing manifest.json and raw/frame_*.npz")
    args = parser.parse_args()

    manifest_path = repair_run(Path(args.run_root).expanduser())
    print(manifest_path)


if __name__ == "__main__":
    main()
