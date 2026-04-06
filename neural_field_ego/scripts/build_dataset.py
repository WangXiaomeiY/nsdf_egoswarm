from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.sampling import SamplingRatios, sample_query_points
from src.utils.geometry import (
    LocalVolume,
    analytic_sphere_distance_and_grad,
    analytic_sphere_range_image,
    generate_random_sphere_scene,
)
from src.utils.io import ensure_dir, load_yaml, save_json, set_seed


def _volume_from_config(config: dict) -> LocalVolume:
    bounds = config["sampling"]["local_volume"]
    return LocalVolume(
        x=tuple(bounds["x"]),
        y=tuple(bounds["y"]),
        z=tuple(bounds["z"]),
    )


def build_split(
    output_dir: Path,
    num_samples: int,
    config: dict,
) -> None:
    """Generate a synthetic split of trainable CNDF samples."""

    output_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = config["data"]
    scene_cfg = config["synthetic_scene"]
    sampling_cfg = config["sampling"]

    hfov_rad = math.radians(float(data_cfg["hfov_deg"]))
    vfov_rad = math.radians(float(data_cfg["vfov_deg"]))
    d_max = float(data_cfg["d_max"])
    volume = _volume_from_config(config)
    ratios = SamplingRatios(
        near_surface=float(sampling_cfg["near_surface_ratio"]),
        free_space=float(sampling_cfg["free_space_ratio"]),
        random_volume=float(sampling_cfg["random_volume_ratio"]),
    )

    for idx in range(num_samples):
        num_spheres = int(
            torch.randint(
                low=int(scene_cfg["min_spheres"]),
                high=int(scene_cfg["max_spheres"]) + 1,
                size=(1,),
            ).item()
        )
        centers, radii = generate_random_sphere_scene(
            num_spheres=num_spheres,
            volume=volume,
            min_radius=float(scene_cfg["min_radius"]),
            max_radius=float(scene_cfg["max_radius"]),
        )
        obs = analytic_sphere_range_image(
            centers,
            radii,
            height=int(data_cfg["image_height"]),
            width=int(data_cfg["image_width"]),
            hfov_rad=hfov_rad,
            vfov_rad=vfov_rad,
            d_max=d_max,
        )
        query_points = sample_query_points(
            obs=obs,
            num_points=int(data_cfg["num_query_points"]),
            hfov_rad=hfov_rad,
            vfov_rad=vfov_rad,
            ratios=ratios,
            volume=volume,
            near_surface_std=float(sampling_cfg["near_surface_std"]),
        )
        target_distance, target_grad = analytic_sphere_distance_and_grad(query_points, centers, radii, d_max)
        sample = {
            "obs": obs,
            "query_points": query_points,
            "target_distance": target_distance,
            "target_grad": target_grad,
            "valid_mask": torch.ones_like(target_distance),
            "scene_centers": centers,
            "scene_radii": radii,
        }
        torch.save(sample, output_dir / f"sample_{idx:05d}.pt")


def main() -> None:
    """CLI entrypoint for synthetic teacher-field dataset generation."""

    parser = argparse.ArgumentParser(description="Build a trainable synthetic CNDF dataset.")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to the YAML config file.")
    parser.add_argument("--output-root", default="data/toy", help="Output root containing train/ and val/.")
    parser.add_argument("--train-count", type=int, default=None, help="Override the number of train samples.")
    parser.add_argument("--val-count", type=int, default=None, help="Override the number of val samples.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    set_seed(int(config["seed"]))

    output_root = ensure_dir(args.output_root)
    train_count = args.train_count or int(config["synthetic_scene"]["train_samples"])
    val_count = args.val_count or int(config["synthetic_scene"]["val_samples"])

    build_split(output_root / "train", train_count, config)
    build_split(output_root / "val", val_count, config)
    save_json({"train_samples": train_count, "val_samples": val_count}, output_root / "metadata.json")
    print(f"dataset ready at {output_root}")


if __name__ == "__main__":
    main()
