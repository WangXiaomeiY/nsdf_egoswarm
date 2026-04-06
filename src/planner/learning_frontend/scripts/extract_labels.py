#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
NEURAL_FIELD_ROOT = WORKSPACE_ROOT / "neural_field_ego"
if str(NEURAL_FIELD_ROOT) not in sys.path:
    sys.path.insert(0, str(NEURAL_FIELD_ROOT))

from src.datasets.sampling import (
    AuthorStyleSamplingConfig,
    SamplingRatios,
    sample_near_surface,
    sample_path_corridor,
    sample_query_points,
    sample_query_points_author_style,
)
from src.utils.geometry import (  # noqa: E402
    LocalVolume,
    point_cloud_distance_and_grad,
    project_body_cloud_to_range_image,
    rotate_vectors_world_to_body,
    transform_points_world_to_body,
    visibility_support_labels,
)
from src.utils.io import load_yaml, set_seed  # noqa: E402


def load_raw_frame(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as loaded:
        return {key: loaded[key] for key in loaded.files}


def sample_gradient_focus_points(
    obs: torch.Tensor,
    query_path_body: torch.Tensor,
    cloud_body: torch.Tensor,
    num_points: int,
    d_max: float,
    hfov_rad: float,
    vfov_rad: float,
    support_margin: float,
    min_valid_range: float,
    candidate_multiplier: float,
    distance_threshold: float,
    near_surface_std: float,
    corridor_ratio: float,
    corridor_lateral_radius: float,
    corridor_vertical_radius: float,
    corridor_longitudinal_std: float,
) -> torch.Tensor:
    if num_points <= 0:
        return torch.zeros((0, 3), dtype=torch.float32, device=obs.device)
    if cloud_body.numel() == 0:
        return torch.zeros((num_points, 3), dtype=torch.float32, device=obs.device)

    candidate_count = max(num_points, int(round(num_points * max(candidate_multiplier, 1.0))))
    corridor_candidate_count = 0
    if query_path_body.shape[0] > 0 and corridor_ratio > 0.0:
        corridor_candidate_count = min(candidate_count, int(round(candidate_count * corridor_ratio)))
    surface_candidate_count = max(0, candidate_count - corridor_candidate_count)

    candidates: list[torch.Tensor] = []
    if surface_candidate_count > 0:
        candidates.append(
            sample_near_surface(
                obs,
                surface_candidate_count,
                hfov_rad,
                vfov_rad,
                noise_std=near_surface_std,
            )
        )
    if corridor_candidate_count > 0:
        candidates.append(
            sample_path_corridor(
                query_path_body,
                corridor_candidate_count,
                lateral_radius=corridor_lateral_radius,
                vertical_radius=corridor_vertical_radius,
                longitudinal_std=corridor_longitudinal_std,
            )
        )
    merged = torch.cat(candidates, dim=0) if candidates else torch.zeros((0, 3), dtype=torch.float32, device=obs.device)
    if merged.shape[0] == 0:
        return torch.zeros((num_points, 3), dtype=torch.float32, device=obs.device)

    candidate_distance, _ = point_cloud_distance_and_grad(merged, cloud_body, d_max)
    candidate_support, candidate_known = visibility_support_labels(
        merged,
        obs,
        hfov_rad=hfov_rad,
        vfov_rad=vfov_rad,
        support_margin=support_margin,
        min_valid_range=min_valid_range,
    )

    known_mask = candidate_known.squeeze(-1)
    support_mask = candidate_support.squeeze(-1)
    near_mask = candidate_distance.squeeze(-1) <= distance_threshold

    focused = merged[known_mask & support_mask & near_mask]
    if focused.shape[0] < num_points:
        focused = merged[known_mask & near_mask]
    if focused.shape[0] >= num_points:
        indices = torch.randperm(focused.shape[0], device=focused.device)[:num_points]
        return focused[indices]

    ranking = candidate_distance.squeeze(-1).clone()
    ranking = torch.where(known_mask, ranking, ranking + d_max * 2.0)
    order = torch.argsort(ranking)
    supplement = merged[order[: min(num_points, merged.shape[0])]]
    selected = supplement if focused.shape[0] == 0 else torch.cat([focused, supplement], dim=0)
    if selected.shape[0] < num_points:
        padding = sample_near_surface(
            obs,
            num_points - selected.shape[0],
            hfov_rad,
            vfov_rad,
            noise_std=near_surface_std,
        )
        selected = torch.cat([selected, padding], dim=0)
    return selected[:num_points]


def _orthonormal_basis_from_normals(normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if normals.numel() == 0:
        empty = torch.zeros_like(normals)
        return empty, empty

    reference_x = torch.tensor([1.0, 0.0, 0.0], dtype=normals.dtype, device=normals.device).expand_as(normals)
    reference_y = torch.tensor([0.0, 1.0, 0.0], dtype=normals.dtype, device=normals.device).expand_as(normals)
    use_y = normals[:, 0].abs() > 0.9
    reference = torch.where(use_y.unsqueeze(-1), reference_y, reference_x)
    tangent_1 = torch.cross(normals, reference, dim=-1)
    tangent_1 = torch.nn.functional.normalize(tangent_1, dim=-1)
    tangent_2 = torch.cross(normals, tangent_1, dim=-1)
    tangent_2 = torch.nn.functional.normalize(tangent_2, dim=-1)
    return tangent_1, tangent_2


def sample_classic_teacher_points(
    classic_samples_world: np.ndarray,
    odom_position_world: torch.Tensor,
    odom_quaternion_wxyz: torch.Tensor,
    num_points: int,
    d_max: float,
    normal_std: float,
    tangent_std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if num_points <= 0:
        empty_points = torch.zeros((0, 3), dtype=torch.float32)
        empty_distance = torch.zeros((0, 1), dtype=torch.float32)
        empty_grad = torch.zeros((0, 3), dtype=torch.float32)
        return empty_points, empty_distance, empty_grad

    samples = torch.from_numpy(np.asarray(classic_samples_world, dtype=np.float32)).float()
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] < 7:
        empty_points = torch.zeros((0, 3), dtype=torch.float32)
        empty_distance = torch.zeros((0, 1), dtype=torch.float32)
        empty_grad = torch.zeros((0, 3), dtype=torch.float32)
        return empty_points, empty_distance, empty_grad

    sample_points_world = samples[:, 0:3]
    sample_gradients_world = samples[:, 3:6]
    sample_clearances = samples[:, 6:7]

    grad_norm = torch.linalg.norm(sample_gradients_world, dim=-1)
    valid = torch.isfinite(sample_points_world).all(dim=-1) & torch.isfinite(sample_gradients_world).all(dim=-1)
    valid = valid & torch.isfinite(sample_clearances).squeeze(-1) & (grad_norm > 1.0e-6)
    if not bool(valid.any()):
        empty_points = torch.zeros((0, 3), dtype=torch.float32)
        empty_distance = torch.zeros((0, 1), dtype=torch.float32)
        empty_grad = torch.zeros((0, 3), dtype=torch.float32)
        return empty_points, empty_distance, empty_grad

    sample_points_world = sample_points_world[valid]
    sample_gradients_world = torch.nn.functional.normalize(sample_gradients_world[valid], dim=-1)
    sample_clearances = sample_clearances[valid]

    sample_points_body = transform_points_world_to_body(sample_points_world, odom_position_world, odom_quaternion_wxyz)
    sample_gradients_body = rotate_vectors_world_to_body(sample_gradients_world, odom_quaternion_wxyz)
    sample_gradients_body = torch.nn.functional.normalize(sample_gradients_body, dim=-1)

    # Bias toward near-obstacle samples so the stronger teacher focuses where planner gradients matter.
    abs_clearance = sample_clearances.abs().squeeze(-1)
    sample_weights = 1.0 / abs_clearance.clamp_min(0.05)
    sample_weights = sample_weights / sample_weights.sum().clamp_min(1.0e-6)
    chosen = torch.multinomial(sample_weights, num_samples=num_points, replacement=True)

    base_points = sample_points_body[chosen]
    base_gradients = sample_gradients_body[chosen]
    base_clearances = sample_clearances[chosen]
    tangent_1, tangent_2 = _orthonormal_basis_from_normals(base_gradients)

    normal_offset = torch.randn((num_points, 1), dtype=base_points.dtype, device=base_points.device) * normal_std
    tangent_offset_1 = torch.randn((num_points, 1), dtype=base_points.dtype, device=base_points.device) * tangent_std
    tangent_offset_2 = torch.randn((num_points, 1), dtype=base_points.dtype, device=base_points.device) * tangent_std

    query_points = (
        base_points
        + normal_offset * base_gradients
        + tangent_offset_1 * tangent_1
        + tangent_offset_2 * tangent_2
    )
    target_distance = (base_clearances + normal_offset).abs().clamp(0.0, d_max)
    target_grad = base_gradients
    return query_points, target_distance, target_grad


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert recorded sim frames into trainable CNDF samples.")
    parser.add_argument("raw_dir", help="Directory containing raw frame_*.npz files.")
    parser.add_argument("output_dir", help="Directory where trainable `.pt` samples will be written.")
    parser.add_argument("--config", default=str(NEURAL_FIELD_ROOT / "configs" / "train.yaml"), help="CNDF train config.")
    parser.add_argument(
        "--frame-list",
        default="",
        help="Optional JSON or text file listing raw frame names/indices to extract.",
    )
    parser.add_argument("--fx", type=float, default=387.229248046875, help="Depth camera focal length fx.")
    parser.add_argument("--fy", type=float, default=387.229248046875, help="Depth camera focal length fy.")
    parser.add_argument("--max-cloud-points", type=int, default=6000, help="Optional cloud downsampling limit.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    set_seed(int(config["seed"]))

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = config["data"]
    sampling_cfg = config["sampling"]
    d_max = float(data_cfg["d_max"])
    image_height = int(data_cfg["image_height"])
    image_width = int(data_cfg["image_width"])
    hfov_rad = math.radians(float(data_cfg.get("hfov_deg", 90.0)))
    vfov_rad = math.radians(float(data_cfg.get("vfov_deg", 45.0)))
    ratios = SamplingRatios(
        near_surface=float(sampling_cfg["near_surface_ratio"]),
        free_space=float(sampling_cfg["free_space_ratio"]),
        random_volume=float(sampling_cfg["random_volume_ratio"]),
    )
    sampling_strategy = str(sampling_cfg.get("strategy", "default")).strip().lower()
    if sampling_strategy not in {"default", "author_style"}:
        raise ValueError(f"Unsupported sampling.strategy: {sampling_strategy}")
    author_style_cfg_raw = sampling_cfg.get("author_style", {})
    author_style_sampling = AuthorStyleSamplingConfig(
        obstacle_ratio=float(author_style_cfg_raw.get("obstacle_ratio", 0.4)),
        ball_ratio=float(author_style_cfg_raw.get("ball_ratio", 0.2)),
        margin_ratio=float(author_style_cfg_raw.get("margin_ratio", 0.15)),
        obstacle_noise_std=float(author_style_cfg_raw.get("obstacle_noise_std", 0.1)),
        close_ball_size=float(author_style_cfg_raw.get("close_ball_size", 0.75)),
        margin_percent=float(author_style_cfg_raw.get("margin_percent", 40.0)),
    )
    corridor_ratio = max(0.0, float(sampling_cfg.get("corridor_ratio", 0.0)))
    corridor_lateral_radius = float(sampling_cfg.get("corridor_lateral_radius", 0.35))
    corridor_vertical_radius = float(sampling_cfg.get("corridor_vertical_radius", 0.25))
    corridor_longitudinal_std = float(sampling_cfg.get("corridor_longitudinal_std", 0.05))
    gradient_focus_ratio = max(0.0, float(sampling_cfg.get("gradient_focus_ratio", 0.0)))
    gradient_focus_candidate_multiplier = float(sampling_cfg.get("gradient_focus_candidate_multiplier", 6.0))
    gradient_focus_distance_threshold = float(
        sampling_cfg.get("gradient_focus_distance_threshold", sampling_cfg.get("near_surface_threshold", 0.25))
    )
    gradient_focus_corridor_ratio = max(0.0, float(sampling_cfg.get("gradient_focus_corridor_ratio", 0.5)))
    gradient_focus_near_surface_std = float(
        sampling_cfg.get("gradient_focus_near_surface_std", sampling_cfg["near_surface_std"])
    )
    labeling_cfg = config.get("labeling", {})
    support_margin = float(labeling_cfg.get("support_margin", 0.10))
    min_valid_range = float(labeling_cfg.get("min_valid_range", 1.0e-3))
    classic_teacher_ratio = max(0.0, float(labeling_cfg.get("classic_teacher_ratio", 0.0)))
    classic_teacher_normal_std = float(labeling_cfg.get("classic_teacher_normal_std", 0.03))
    classic_teacher_tangent_std = float(labeling_cfg.get("classic_teacher_tangent_std", 0.06))
    teacher_gradient_mode = str(labeling_cfg.get("teacher_gradient_mode", "nearest"))
    teacher_gradient_knn = int(labeling_cfg.get("teacher_gradient_knn", 8))
    teacher_gradient_bandwidth = float(labeling_cfg.get("teacher_gradient_bandwidth", 0.08))
    teacher_gradient_distance_scale = float(labeling_cfg.get("teacher_gradient_distance_scale", 0.5))
    volume = LocalVolume(
        x=tuple(sampling_cfg["local_volume"]["x"]),
        y=tuple(sampling_cfg["local_volume"]["y"]),
        z=tuple(sampling_cfg["local_volume"]["z"]),
    )

    frames = sorted(raw_dir.glob("frame_*.npz"))
    if not frames:
        raise FileNotFoundError(f"No raw frames found in {raw_dir}")

    if args.frame_list:
        frame_list_path = Path(args.frame_list)
        if not frame_list_path.is_file():
            raise FileNotFoundError(f"frame list not found: {frame_list_path}")
        selected_names: set[str] = set()
        selected_indices: set[int] = set()
        if frame_list_path.suffix.lower() == ".json":
            payload = json.loads(frame_list_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                candidates = (
                    payload.get("selected_frame_names")
                    or payload.get("frame_names")
                    or payload.get("selected_frames")
                    or payload.get("frames")
                    or []
                )
            else:
                candidates = payload
        else:
            candidates = [line.strip() for line in frame_list_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        for item in candidates:
            if isinstance(item, str):
                name = item.strip()
                if not name:
                    continue
                if name.isdigit():
                    selected_indices.add(int(name))
                else:
                    selected_names.add(name)
            elif isinstance(item, int):
                selected_indices.add(int(item))
            elif isinstance(item, dict):
                frame_name = str(item.get("frame_name", "")).strip()
                if frame_name:
                    selected_names.add(frame_name)
                frame_index = item.get("frame_index")
                if isinstance(frame_index, int):
                    selected_indices.add(int(frame_index))

        filtered_frames: list[Path] = []
        for frame_path in frames:
            stem = frame_path.stem
            suffix = stem.removeprefix("frame_")
            frame_index = int(suffix) if suffix.isdigit() else None
            if frame_path.name in selected_names or stem in selected_names:
                filtered_frames.append(frame_path)
            elif frame_index is not None and frame_index in selected_indices:
                filtered_frames.append(frame_path)
        frames = filtered_frames
        if not frames:
            raise FileNotFoundError(f"No raw frames matched frame list {frame_list_path}")

    extracted_frame_names: list[str] = []
    extracted_timestamps_ns: list[int] = []
    for index, frame_path in enumerate(frames):
        raw = load_raw_frame(frame_path)

        cloud_world = torch.from_numpy(raw.get("cloud_world", np.zeros((0, 3), dtype=np.float32))).float()
        odom_position = torch.from_numpy(raw["odom_position_world"]).float()
        odom_quaternion = torch.from_numpy(raw["odom_quaternion_wxyz"]).float()
        cloud_body = transform_points_world_to_body(cloud_world, odom_position, odom_quaternion)

        if args.max_cloud_points > 0 and cloud_body.shape[0] > args.max_cloud_points:
            indices = torch.randperm(cloud_body.shape[0])[: args.max_cloud_points]
            cloud_body = cloud_body[indices]

        raw_obs = torch.from_numpy(raw.get("obs", np.zeros((1, image_height, image_width), dtype=np.float32))).float()
        has_depth = bool(int(raw.get("has_depth", np.asarray([1], dtype=np.uint8))[0]))
        depth_valid = bool(torch.any(torch.isfinite(raw_obs) & (raw_obs > 0.0)))
        reference_path_world = torch.from_numpy(
            raw.get("reference_path_world", np.zeros((0, 3), dtype=np.float32))
        ).float()
        optimizer_query_path_world = torch.from_numpy(
            raw.get("optimizer_query_path_world", np.zeros((0, 3), dtype=np.float32))
        ).float()
        query_path_world = optimizer_query_path_world if optimizer_query_path_world.shape[0] >= 2 else reference_path_world
        query_path_body = (
            transform_points_world_to_body(query_path_world, odom_position, odom_quaternion)
            if query_path_world.shape[0] > 0
            else torch.zeros((0, 3), dtype=torch.float32)
        )
        classic_field_samples_world = raw.get("classic_field_samples_world", np.zeros((0, 9), dtype=np.float32))

        if has_depth and depth_valid:
            obs = raw_obs
        else:
            max_range = max(
                float(d_max),
                float(volume.x[1]),
                float(torch.linalg.norm(cloud_body, dim=-1).max().item()) if cloud_body.numel() > 0 else 0.0,
            )
            obs = project_body_cloud_to_range_image(
                cloud_body,
                height=image_height,
                width=image_width,
                hfov_rad=hfov_rad,
                vfov_rad=vfov_rad,
                max_range=max_range,
            ).cpu()

        total_query_points = int(data_cfg["num_query_points"])
        remaining_query_points = total_query_points
        classic_teacher_points_count = 0
        if classic_teacher_ratio > 0.0 and classic_field_samples_world.size > 0:
            classic_teacher_points_count = min(
                remaining_query_points,
                int(round(total_query_points * classic_teacher_ratio)),
            )
            remaining_query_points -= classic_teacher_points_count
        gradient_focus_points_count = 0
        if gradient_focus_ratio > 0.0 and cloud_body.shape[0] > 0:
            gradient_focus_points_count = min(
                remaining_query_points,
                int(round(total_query_points * gradient_focus_ratio)),
            )
            remaining_query_points -= gradient_focus_points_count

        corridor_points_count = 0
        if corridor_ratio > 0.0 and query_path_body.shape[0] > 0 and remaining_query_points > 0:
            corridor_points_count = min(
                remaining_query_points,
                int(round(total_query_points * corridor_ratio)),
            )
            remaining_query_points -= corridor_points_count

        base_query_points_count = max(0, remaining_query_points)

        sampled_groups: list[torch.Tensor] = []
        classic_override_slice: slice | None = None
        classic_override_points = torch.zeros((0, 3), dtype=torch.float32)
        classic_override_distance = torch.zeros((0, 1), dtype=torch.float32)
        classic_override_grad = torch.zeros((0, 3), dtype=torch.float32)
        if classic_teacher_points_count > 0:
            classic_override_points, classic_override_distance, classic_override_grad = sample_classic_teacher_points(
                classic_samples_world=classic_field_samples_world,
                odom_position_world=odom_position,
                odom_quaternion_wxyz=odom_quaternion,
                num_points=classic_teacher_points_count,
                d_max=d_max,
                normal_std=classic_teacher_normal_std,
                tangent_std=classic_teacher_tangent_std,
            )
            if classic_override_points.shape[0] > 0:
                classic_override_slice = slice(0, classic_override_points.shape[0])
                sampled_groups.append(classic_override_points)
        if gradient_focus_points_count > 0:
            sampled_groups.append(
                sample_gradient_focus_points(
                    obs=obs,
                    query_path_body=query_path_body,
                    cloud_body=cloud_body,
                    num_points=gradient_focus_points_count,
                    d_max=d_max,
                    hfov_rad=hfov_rad,
                    vfov_rad=vfov_rad,
                    support_margin=support_margin,
                    min_valid_range=min_valid_range,
                    candidate_multiplier=gradient_focus_candidate_multiplier,
                    distance_threshold=gradient_focus_distance_threshold,
                    near_surface_std=gradient_focus_near_surface_std,
                    corridor_ratio=gradient_focus_corridor_ratio,
                    corridor_lateral_radius=corridor_lateral_radius,
                    corridor_vertical_radius=corridor_vertical_radius,
                    corridor_longitudinal_std=corridor_longitudinal_std,
                )
            )
        if base_query_points_count > 0:
            if sampling_strategy == "author_style":
                sampled_groups.append(
                    sample_query_points_author_style(
                        obs=obs,
                        num_points=base_query_points_count,
                        d_max=d_max,
                        hfov_rad=hfov_rad,
                        vfov_rad=vfov_rad,
                        config=author_style_sampling,
                    )
                )
            else:
                sampled_groups.append(
                    sample_query_points(
                        obs=obs,
                        num_points=base_query_points_count,
                        hfov_rad=hfov_rad,
                        vfov_rad=vfov_rad,
                        ratios=ratios,
                        volume=volume,
                        near_surface_std=float(sampling_cfg["near_surface_std"]),
                    )
                )
        if corridor_points_count > 0:
            sampled_groups.append(
                sample_path_corridor(
                    query_path_body,
                    num_points=corridor_points_count,
                    lateral_radius=corridor_lateral_radius,
                    vertical_radius=corridor_vertical_radius,
                    longitudinal_std=corridor_longitudinal_std,
                )
            )

        query_points = torch.cat(sampled_groups, dim=0) if sampled_groups else torch.zeros((0, 3), dtype=torch.float32)
        if query_points.shape[0] > total_query_points:
            query_points = query_points[:total_query_points]
        elif query_points.shape[0] < total_query_points:
            if sampling_strategy == "author_style":
                padding = sample_query_points_author_style(
                    obs=obs,
                    num_points=total_query_points - query_points.shape[0],
                    d_max=d_max,
                    hfov_rad=hfov_rad,
                    vfov_rad=vfov_rad,
                    config=author_style_sampling,
                )
            else:
                padding = sample_query_points(
                    obs=obs,
                    num_points=total_query_points - query_points.shape[0],
                    hfov_rad=hfov_rad,
                    vfov_rad=vfov_rad,
                    ratios=ratios,
                    volume=volume,
                    near_surface_std=float(sampling_cfg["near_surface_std"]),
                )
            query_points = torch.cat([query_points, padding], dim=0)

        target_distance, target_grad = point_cloud_distance_and_grad(
            query_points,
            cloud_body,
            d_max,
            gradient_mode=teacher_gradient_mode,
            gradient_knn=teacher_gradient_knn,
            gradient_bandwidth=teacher_gradient_bandwidth,
            gradient_distance_scale=teacher_gradient_distance_scale,
        )
        classic_teacher_mask = torch.zeros_like(target_distance, dtype=torch.bool)
        if classic_override_slice is not None:
            target_distance[classic_override_slice] = classic_override_distance
            target_grad[classic_override_slice] = classic_override_grad
            classic_teacher_mask[classic_override_slice] = True
        target_support, known_mask = visibility_support_labels(
            query_points,
            obs,
            hfov_rad=hfov_rad,
            vfov_rad=vfov_rad,
            support_margin=support_margin,
            min_valid_range=min_valid_range,
        )
        valid_mask = torch.ones_like(target_distance) if cloud_body.shape[0] > 0 else torch.zeros_like(target_distance)
        has_target_grad = valid_mask.to(dtype=torch.bool)

        sample = {
            "obs": obs,
            "query_points": query_points,
            "target_distance": target_distance,
            "target_grad": target_grad,
            "has_target_grad": has_target_grad,
            "classic_teacher_mask": classic_teacher_mask,
            "valid_mask": valid_mask,
            "target_support": target_support,
            "known_mask": known_mask,
            "cloud_body": cloud_body,
            "reference_path_world": reference_path_world,
            "optimizer_query_path_world": optimizer_query_path_world,
            "query_path_world": query_path_world,
            "query_path_body": query_path_body,
            "classic_field_samples_world": torch.from_numpy(np.asarray(classic_field_samples_world, dtype=np.float32)).float(),
            "source_frame_name": frame_path.name,
            "source_timestamp_ns": int(raw.get("timestamp_ns", np.asarray([0], dtype=np.int64))[0]),
        }
        torch.save(sample, output_dir / f"sample_{index:05d}.pt")
        extracted_frame_names.append(frame_path.name)
        extracted_timestamps_ns.append(int(sample["source_timestamp_ns"]))

        metadata = {
        "raw_dir": str(raw_dir),
        "output_dir": str(output_dir),
        "num_samples": len(frames),
        "fx": args.fx,
        "fy": args.fy,
        "source_frame_names": extracted_frame_names,
        "source_timestamps_ns": extracted_timestamps_ns,
        "frame_list": str(args.frame_list) if args.frame_list else "",
        "sampling_strategy": sampling_strategy,
        "author_style_sampling": {
            "obstacle_ratio": author_style_sampling.obstacle_ratio,
            "ball_ratio": author_style_sampling.ball_ratio,
            "margin_ratio": author_style_sampling.margin_ratio,
            "obstacle_noise_std": author_style_sampling.obstacle_noise_std,
            "close_ball_size": author_style_sampling.close_ball_size,
            "margin_percent": author_style_sampling.margin_percent,
        },
        "teacher_gradient_mode": teacher_gradient_mode,
        "teacher_gradient_knn": teacher_gradient_knn,
        "teacher_gradient_bandwidth": teacher_gradient_bandwidth,
        "teacher_gradient_distance_scale": teacher_gradient_distance_scale,
        "classic_teacher_ratio": classic_teacher_ratio,
        "classic_teacher_normal_std": classic_teacher_normal_std,
        "classic_teacher_tangent_std": classic_teacher_tangent_std,
        }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"converted {len(frames)} frames into {output_dir}")


if __name__ == "__main__":
    main()
