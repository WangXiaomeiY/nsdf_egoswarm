#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


SUM_KEYS = [
    "saved_frames",
    "max_frames",
    "saved_with_depth",
    "trigger_seen",
    "depth_callbacks",
    "cloud_callbacks",
    "reference_path_callbacks",
    "optimizer_query_path_callbacks",
    "skip_sampler_stride",
    "skip_no_odom",
    "skip_no_plan",
    "skip_no_depth",
    "skip_no_geometry",
]


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def aggregate(split: str, output_root: Path, run_roots: list[Path]) -> Path:
    split_root = output_root / f"{split}_raw"
    raw_root = split_root / "raw"
    if split_root.exists():
        shutil.rmtree(split_root)
    raw_root.mkdir(parents=True, exist_ok=True)

    source_manifests: list[dict] = []
    frame_index = 0

    for run_root in run_roots:
        manifest_path = run_root / "manifest.json"
        raw_dir = run_root / "raw"
        manifest = load_manifest(manifest_path)
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"raw dir missing: {raw_dir}")

        frame_paths = sorted(raw_dir.glob("frame_*.npz"))
        if not frame_paths:
            raise RuntimeError(f"no frames found under {raw_dir}")

        for frame_path in frame_paths:
            target = raw_root / f"frame_{frame_index:05d}.npz"
            link_or_copy(frame_path, target)
            frame_index += 1

        source_manifests.append(manifest)

    if not source_manifests:
        raise RuntimeError(f"no manifests provided for split={split}")

    first = source_manifests[0]
    aggregate_manifest = {
        "run_name": f"{split}_raw",
        "require_depth": bool(first.get("require_depth", True)),
        "require_plan_success": bool(first.get("require_plan_success", True)),
        "save_every_n_frames": int(first.get("save_every_n_frames", 1)),
        "image_height": int(first.get("image_height", 64)),
        "image_width": int(first.get("image_width", 256)),
        "raw_dir": str(raw_root.resolve()),
        "num_runs": len(source_manifests),
        "source_run_names": [manifest.get("run_name") for manifest in source_manifests],
        "source_manifests": [str((run_root / "manifest.json").resolve()) for run_root in run_roots],
    }

    for key in SUM_KEYS:
        aggregate_manifest[key] = int(sum(int(manifest.get(key, 0)) for manifest in source_manifests))

    for key in ["last_depth_valid_pixels", "last_depth_max", "last_cloud_size", "last_effective_query_points"]:
        aggregate_manifest[key] = source_manifests[-1].get(key)

    manifest_path = split_root / "manifest.json"
    manifest_path.write_text(json.dumps(aggregate_manifest, indent=2), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate strict per-run depth recordings into one official split.")
    parser.add_argument("--split", required=True, help="Split name, e.g. train/val/test.")
    parser.add_argument("--output-root", required=True, help="Official suite root.")
    parser.add_argument("run_roots", nargs="+", help="One or more per-run recording roots.")
    args = parser.parse_args()

    run_roots = [Path(path).expanduser().resolve() for path in args.run_roots]
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = aggregate(args.split, output_root, run_roots)
    print(manifest_path)


if __name__ == "__main__":
    main()
