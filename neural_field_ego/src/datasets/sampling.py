from __future__ import annotations

from dataclasses import dataclass

import torch

from src.utils.geometry import LocalVolume, depth_to_points, make_camera_rays


@dataclass(frozen=True)
class SamplingRatios:
    """Ratios for near-surface, free-space, and random local-volume sampling."""

    near_surface: float = 0.4
    free_space: float = 0.3
    random_volume: float = 0.3

    def normalized(self) -> tuple[float, float, float]:
        total = self.near_surface + self.free_space + self.random_volume
        if total <= 0.0:
            raise ValueError("Sampling ratios must sum to a positive value.")
        return (
            self.near_surface / total,
            self.free_space / total,
            self.random_volume / total,
        )


@dataclass(frozen=True)
class AuthorStyleSamplingConfig:
    """Sampling ratios inspired by sdf-nmpc author training."""

    obstacle_ratio: float = 0.4
    ball_ratio: float = 0.2
    margin_ratio: float = 0.15
    obstacle_noise_std: float = 0.1
    close_ball_size: float = 0.75
    margin_percent: float = 40.0

    def counts(self, num_points: int) -> tuple[int, int, int, int]:
        num_ball = int(round(num_points * self.ball_ratio))
        num_obs = int(round(num_points * self.obstacle_ratio))
        num_margin = int(round(num_points * self.margin_ratio))
        num_frustum = max(0, num_points - num_ball - num_obs - num_margin)
        return num_frustum, num_ball, num_obs, num_margin


def sample_random_local_volume(
    num_points: int,
    volume: LocalVolume = LocalVolume(),
    device: torch.device | None = None,
) -> torch.Tensor:
    """Uniformly sample body-frame points from the configured local volume."""

    points = torch.empty(num_points, 3, device=device, dtype=torch.float32)
    points[:, 0].uniform_(volume.x[0], volume.x[1])
    points[:, 1].uniform_(volume.y[0], volume.y[1])
    points[:, 2].uniform_(volume.z[0], volume.z[1])
    return points


def sample_points_in_ball(
    num_points: int,
    ball_radius: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample points uniformly inside a 3D ball centered at the origin."""

    radii = torch.rand(num_points, device=device, dtype=torch.float32).pow(1.0 / 3.0) * abs(ball_radius)
    azimuth = torch.empty(num_points, device=device, dtype=torch.float32).uniform_(-torch.pi, torch.pi)
    elevation = torch.asin(torch.empty(num_points, device=device, dtype=torch.float32).uniform_(-1.0, 1.0))
    cos_elevation = torch.cos(elevation)

    points = torch.zeros(num_points, 3, device=device, dtype=torch.float32)
    points[:, 0] = radii * cos_elevation * torch.cos(azimuth)
    points[:, 1] = radii * cos_elevation * torch.sin(azimuth)
    points[:, 2] = radii * torch.sin(elevation)
    return points


def sample_points_in_frustum(
    num_points: int,
    d_max: float,
    hfov_rad: float,
    vfov_rad: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample points inside the body-frame sensor frustum."""

    half_h = hfov_rad / 2.0
    half_v = vfov_rad / 2.0
    radius = torch.rand(num_points, device=device, dtype=torch.float32).pow(1.0 / 3.0) * float(d_max)
    azimuth = torch.empty(num_points, device=device, dtype=torch.float32).uniform_(-half_h, half_h)
    elevation = torch.empty(num_points, device=device, dtype=torch.float32).uniform_(-half_v, half_v)
    cos_elevation = torch.cos(elevation)

    points = torch.zeros(num_points, 3, device=device, dtype=torch.float32)
    points[:, 0] = radius * cos_elevation * torch.cos(azimuth)
    points[:, 1] = radius * cos_elevation * torch.sin(azimuth)
    points[:, 2] = radius * torch.sin(elevation)
    return points


def sample_points_in_frustum_margin(
    num_points: int,
    d_max: float,
    hfov_rad: float,
    vfov_rad: float,
    margin_percent: float = 20.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample points in the angular and radial margin outside the nominal frustum."""

    if num_points <= 0:
        return torch.zeros((0, 3), device=device, dtype=torch.float32)

    half_h = hfov_rad / 2.0
    half_v = vfov_rad / 2.0
    half_h_margin = min(torch.pi / 2, half_h * (100.0 + margin_percent) / 100.0)
    half_v_margin = min(torch.pi / 2 - 1.0e-4, half_v * (100.0 + margin_percent) / 100.0)
    d_max_margin = float(d_max) * (100.0 + margin_percent / 2.0) / 100.0

    n = max(1, num_points // 5)
    splits = [n, n, n, n, max(0, num_points - 4 * n)]

    azimuth_chunks: list[torch.Tensor] = []
    elevation_chunks: list[torch.Tensor] = []
    radius_chunks: list[torch.Tensor] = []

    for chunk_idx, chunk_size in enumerate(splits):
        if chunk_size <= 0:
            continue
        radius = torch.rand(chunk_size, device=device, dtype=torch.float32).pow(1.0 / 3.0)
        if chunk_idx == 0:
            azimuth = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(half_h, half_h_margin)
            elevation = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_v_margin, half_v_margin)
            radius = radius * d_max_margin
        elif chunk_idx == 1:
            azimuth = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_h_margin, -half_h)
            elevation = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_v_margin, half_v_margin)
            radius = radius * d_max_margin
        elif chunk_idx == 2:
            azimuth = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_h_margin, half_h_margin)
            elevation = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(half_v, half_v_margin)
            radius = radius * d_max_margin
        elif chunk_idx == 3:
            azimuth = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_h_margin, half_h_margin)
            elevation = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_v_margin, -half_v)
            radius = radius * d_max_margin
        else:
            azimuth = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_h, half_h)
            elevation = torch.empty(chunk_size, device=device, dtype=torch.float32).uniform_(-half_v, half_v)
            radius = radius * max(d_max_margin - float(d_max), 1.0e-6) + float(d_max)

        azimuth_chunks.append(azimuth)
        elevation_chunks.append(elevation)
        radius_chunks.append(radius)

    azimuth = torch.cat(azimuth_chunks, dim=0)
    elevation = torch.cat(elevation_chunks, dim=0)
    radius = torch.cat(radius_chunks, dim=0)
    cos_elevation = torch.cos(elevation)

    points = torch.zeros(num_points, 3, device=device, dtype=torch.float32)
    points[:, 0] = radius * cos_elevation * torch.cos(azimuth)
    points[:, 1] = radius * cos_elevation * torch.sin(azimuth)
    points[:, 2] = radius * torch.sin(elevation)
    return points


def sample_near_surface(
    obs: torch.Tensor,
    num_points: int,
    hfov_rad: float,
    vfov_rad: float,
    noise_std: float = 0.05,
) -> torch.Tensor:
    """Sample points around visible surfaces in the current range image."""

    if obs.ndim == 3:
        obs = obs.squeeze(0)
    surface_points = depth_to_points(obs, hfov_rad, vfov_rad)
    if surface_points.shape[0] == 0:
        return torch.zeros(num_points, 3, device=obs.device, dtype=torch.float32)
    indices = torch.randint(surface_points.shape[0], (num_points,), device=obs.device)
    noise = torch.randn(num_points, 3, device=obs.device) * noise_std
    return surface_points[indices] + noise


def sample_free_space(
    obs: torch.Tensor,
    num_points: int,
    hfov_rad: float,
    vfov_rad: float,
    min_fraction: float = 0.1,
    max_fraction: float = 0.95,
) -> torch.Tensor:
    """Sample points along rays before the first observed obstacle."""

    if obs.ndim == 3:
        obs = obs.squeeze(0)
    rays = make_camera_rays(obs.shape[0], obs.shape[1], hfov_rad, vfov_rad, device=obs.device).reshape(-1, 3)
    depth = obs.reshape(-1)
    valid = torch.isfinite(depth) & (depth > 0.0)
    valid_rays = rays[valid]
    valid_depth = depth[valid]
    if valid_rays.shape[0] == 0:
        return torch.zeros(num_points, 3, device=obs.device, dtype=torch.float32)
    indices = torch.randint(valid_rays.shape[0], (num_points,), device=obs.device)
    fractions = torch.empty(num_points, 1, device=obs.device).uniform_(min_fraction, max_fraction)
    return valid_rays[indices] * valid_depth[indices].unsqueeze(-1) * fractions


def sample_path_corridor(
    path_points: torch.Tensor,
    num_points: int,
    lateral_radius: float = 0.35,
    vertical_radius: float = 0.25,
    longitudinal_std: float = 0.05,
) -> torch.Tensor:
    """Sample body-frame points inside a local corridor around a path."""

    if num_points <= 0:
        return torch.zeros(0, 3, device=path_points.device, dtype=torch.float32)

    if path_points.ndim != 2 or path_points.shape[-1] != 3 or path_points.shape[0] == 0:
        return torch.zeros(num_points, 3, device=path_points.device, dtype=torch.float32)

    path_points = path_points.to(dtype=torch.float32)
    if path_points.shape[0] == 1:
        anchors = path_points.repeat(num_points, 1)
        forward = torch.tensor([1.0, 0.0, 0.0], device=path_points.device, dtype=torch.float32).repeat(num_points, 1)
    else:
        segment_indices = torch.randint(path_points.shape[0] - 1, (num_points,), device=path_points.device)
        segment_start = path_points[segment_indices]
        segment_end = path_points[segment_indices + 1]
        interp = torch.rand(num_points, 1, device=path_points.device, dtype=torch.float32)
        anchors = segment_start + (segment_end - segment_start) * interp
        forward = segment_end - segment_start

    forward_norm = torch.linalg.norm(forward, dim=-1, keepdim=True).clamp_min(1.0e-6)
    forward = forward / forward_norm

    world_up = torch.tensor([0.0, 0.0, 1.0], device=path_points.device, dtype=torch.float32).expand_as(forward)
    lateral = torch.cross(forward, world_up, dim=-1)
    lateral_norm = torch.linalg.norm(lateral, dim=-1, keepdim=True)
    fallback_lateral = torch.tensor([0.0, 1.0, 0.0], device=path_points.device, dtype=torch.float32).expand_as(forward)
    lateral = torch.where(lateral_norm > 1.0e-4, lateral / lateral_norm.clamp_min(1.0e-6), fallback_lateral)

    vertical = torch.cross(lateral, forward, dim=-1)
    vertical_norm = torch.linalg.norm(vertical, dim=-1, keepdim=True)
    fallback_vertical = torch.tensor([0.0, 0.0, 1.0], device=path_points.device, dtype=torch.float32).expand_as(forward)
    vertical = torch.where(vertical_norm > 1.0e-4, vertical / vertical_norm.clamp_min(1.0e-6), fallback_vertical)

    lateral_offset = torch.empty(num_points, 1, device=path_points.device, dtype=torch.float32).uniform_(
        -abs(lateral_radius), abs(lateral_radius)
    )
    vertical_offset = torch.empty(num_points, 1, device=path_points.device, dtype=torch.float32).uniform_(
        -abs(vertical_radius), abs(vertical_radius)
    )
    longitudinal_offset = torch.randn(num_points, 1, device=path_points.device, dtype=torch.float32) * abs(
        longitudinal_std
    )

    return anchors + forward * longitudinal_offset + lateral * lateral_offset + vertical * vertical_offset


def sample_query_points(
    obs: torch.Tensor,
    num_points: int,
    hfov_rad: float,
    vfov_rad: float,
    ratios: SamplingRatios = SamplingRatios(),
    volume: LocalVolume = LocalVolume(),
    near_surface_std: float = 0.05,
) -> torch.Tensor:
    """Sample a mixed set of near-surface, free-space, and local-volume points."""

    ratio_near, ratio_free, ratio_random = ratios.normalized()
    num_near = int(round(num_points * ratio_near))
    num_free = int(round(num_points * ratio_free))
    num_random = max(0, num_points - num_near - num_free)

    points = [
        sample_near_surface(obs, num_near, hfov_rad, vfov_rad, noise_std=near_surface_std),
        sample_free_space(obs, num_free, hfov_rad, vfov_rad),
        sample_random_local_volume(num_random, volume=volume, device=obs.device),
    ]
    merged = torch.cat(points, dim=0)
    if merged.shape[0] != num_points:
        merged = merged[:num_points]
    return merged


def sample_query_points_author_style(
    obs: torch.Tensor,
    num_points: int,
    d_max: float,
    hfov_rad: float,
    vfov_rad: float,
    config: AuthorStyleSamplingConfig = AuthorStyleSamplingConfig(),
) -> torch.Tensor:
    """Replicate the sdf-nmpc-style frustum/ball/obstacle/margin sampling mix."""

    num_frustum, num_ball, num_obs, num_margin = config.counts(num_points)
    device = obs.device
    points = [
        sample_points_in_frustum(num_frustum, d_max=d_max, hfov_rad=hfov_rad, vfov_rad=vfov_rad, device=device),
        sample_points_in_ball(num_ball, ball_radius=config.close_ball_size, device=device),
        sample_near_surface(obs, num_obs, hfov_rad, vfov_rad, noise_std=config.obstacle_noise_std),
        sample_points_in_frustum_margin(
            num_margin,
            d_max=d_max,
            hfov_rad=hfov_rad,
            vfov_rad=vfov_rad,
            margin_percent=config.margin_percent,
            device=device,
        ),
    ]
    merged = torch.cat(points, dim=0)
    if merged.shape[0] > num_points:
        merged = merged[:num_points]
    elif merged.shape[0] < num_points:
        padding = sample_points_in_frustum(
            num_points - merged.shape[0],
            d_max=d_max,
            hfov_rad=hfov_rad,
            vfov_rad=vfov_rad,
            device=device,
        )
        merged = torch.cat([merged, padding], dim=0)
    return merged
