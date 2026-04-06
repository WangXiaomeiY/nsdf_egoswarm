from __future__ import annotations

import math
from dataclasses import dataclass

import torch


EPS = 1.0e-6


@dataclass(frozen=True)
class LocalVolume:
    """Axis-aligned local body-frame bounds used for sampling."""

    x: tuple[float, float] = (0.0, 4.0)
    y: tuple[float, float] = (-2.5, 2.5)
    z: tuple[float, float] = (-1.0, 1.0)


def degrees_to_radians(degrees: float) -> float:
    """Convert degrees to radians."""

    return math.radians(degrees)


def make_camera_rays(
    height: int,
    width: int,
    hfov_rad: float,
    vfov_rad: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return unit ray directions with body-frame x as the forward axis."""

    y_slopes = torch.linspace(
        -math.tan(hfov_rad / 2.0),
        math.tan(hfov_rad / 2.0),
        width,
        device=device,
        dtype=torch.float32,
    )
    z_slopes = torch.linspace(
        math.tan(vfov_rad / 2.0),
        -math.tan(vfov_rad / 2.0),
        height,
        device=device,
        dtype=torch.float32,
    )
    zz, yy = torch.meshgrid(z_slopes, y_slopes, indexing="ij")
    rays = torch.stack(
        [
            torch.ones_like(yy),
            yy,
            zz,
        ],
        dim=-1,
    )
    return torch.nn.functional.normalize(rays, dim=-1)


def depth_to_points(
    depth_image: torch.Tensor,
    hfov_rad: float,
    vfov_rad: float,
) -> torch.Tensor:
    """Back-project a range image to body-frame 3D points."""

    if depth_image.ndim == 3:
        depth = depth_image.squeeze(0)
    else:
        depth = depth_image
    rays = make_camera_rays(depth.shape[0], depth.shape[1], hfov_rad, vfov_rad, device=depth.device)
    valid = torch.isfinite(depth) & (depth > 0.0)
    points = rays[valid] * depth[valid].unsqueeze(-1)
    return points


def project_points_to_pixels(
    points: torch.Tensor,
    height: int,
    width: int,
    hfov_rad: float,
    vfov_rad: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project body-frame points to image pixels and return `(u, v, valid)`."""

    x = points[..., 0]
    y = points[..., 1]
    z = points[..., 2]
    azimuth = torch.atan2(y, x.clamp_min(EPS))
    elevation = torch.atan2(z, torch.sqrt(x.square() + y.square()).clamp_min(EPS))
    valid = (x > 0.0) & (azimuth.abs() <= hfov_rad / 2.0) & (elevation.abs() <= vfov_rad / 2.0)

    u = ((azimuth / hfov_rad) + 0.5) * (width - 1)
    v = (0.5 - (elevation / vfov_rad)) * (height - 1)
    u = u.clamp(0, width - 1).round().long()
    v = v.clamp(0, height - 1).round().long()
    return u, v, valid


def visibility_support_labels(
    points: torch.Tensor,
    range_image: torch.Tensor,
    hfov_rad: float,
    vfov_rad: float,
    support_margin: float = 0.10,
    min_valid_range: float = 1.0e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(target_support, known_mask)` from a single body-frame range image.

    `known_mask` marks points whose ray has a valid observation.
    `target_support` marks points that are not significantly behind the observed
    surface along the same ray, i.e. points the current observation can support.
    """

    if points.numel() == 0:
        empty = torch.zeros((*points.shape[:-1], 1), dtype=torch.bool, device=points.device)
        return empty, empty.clone()

    if range_image.ndim == 3:
        depth = range_image.squeeze(0)
    else:
        depth = range_image

    u, v, in_fov = project_points_to_pixels(
        points,
        height=depth.shape[0],
        width=depth.shape[1],
        hfov_rad=hfov_rad,
        vfov_rad=vfov_rad,
    )
    sampled_range = torch.zeros_like(points[..., 0])
    if bool(in_fov.any()):
        sampled_range[in_fov] = depth[v[in_fov], u[in_fov]]

    known_mask = in_fov & torch.isfinite(sampled_range) & (sampled_range > min_valid_range)
    point_range = torch.linalg.norm(points, dim=-1)
    target_support = known_mask & (point_range <= sampled_range + support_margin)
    return target_support.unsqueeze(-1), known_mask.unsqueeze(-1)


def analytic_sphere_distance_and_grad(
    points: torch.Tensor,
    sphere_centers: torch.Tensor,
    sphere_radii: torch.Tensor,
    d_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return truncated unsigned clearance and analytical gradients for a sphere scene."""

    flat_points = points.reshape(-1, 3)
    deltas = flat_points[:, None, :] - sphere_centers[None, :, :]
    norms = torch.linalg.norm(deltas, dim=-1).clamp_min(EPS)
    raw_distances = norms - sphere_radii[None, :]
    min_distances, indices = raw_distances.min(dim=-1)
    selected_delta = deltas[torch.arange(flat_points.shape[0], device=flat_points.device), indices]
    gradients = torch.nn.functional.normalize(selected_delta, dim=-1)

    active = (min_distances > 0.0) & (min_distances < d_max)
    gradients = torch.where(active.unsqueeze(-1), gradients, torch.zeros_like(gradients))
    distances = min_distances.clamp(min=0.0, max=d_max).unsqueeze(-1)
    return distances.reshape(*points.shape[:-1], 1), gradients.reshape_as(points)


def analytic_sphere_range_image(
    sphere_centers: torch.Tensor,
    sphere_radii: torch.Tensor,
    height: int,
    width: int,
    hfov_rad: float,
    vfov_rad: float,
    d_max: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Render a simple body-frame range image for a set of spheres."""

    rays = make_camera_rays(height, width, hfov_rad, vfov_rad, device=device).reshape(-1, 3)
    centers = sphere_centers.to(rays.device)
    radii = sphere_radii.to(rays.device)

    proj = rays @ centers.t()
    center_norm_sq = centers.square().sum(dim=-1)
    discriminant = proj.square() - (center_norm_sq.unsqueeze(0) - radii.square().unsqueeze(0))
    valid = discriminant >= 0.0
    sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0.0))
    t_near = proj - sqrt_disc
    t_far = proj + sqrt_disc
    candidates = torch.where(t_near > 0.0, t_near, t_far)
    candidates = torch.where(valid & (candidates > 0.0), candidates, torch.full_like(candidates, float("inf")))
    depth = candidates.min(dim=1).values
    depth = torch.where(torch.isfinite(depth) & (depth <= d_max), depth, torch.full_like(depth, d_max))
    return depth.reshape(1, height, width)


def generate_random_sphere_scene(
    num_spheres: int,
    volume: LocalVolume,
    min_radius: float,
    max_radius: float,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a random analytic sphere scene inside a local body-frame volume."""

    centers = torch.empty(num_spheres, 3, device=device, dtype=torch.float32)
    radii = torch.empty(num_spheres, device=device, dtype=torch.float32).uniform_(min_radius, max_radius)
    centers[:, 0].uniform_(max(volume.x[0], 0.8), volume.x[1] - max_radius)
    centers[:, 1].uniform_(volume.y[0] * 0.7, volume.y[1] * 0.7)
    centers[:, 2].uniform_(volume.z[0] * 0.6, volume.z[1] * 0.6)
    return centers, radii


def quaternion_wxyz_to_rotation_matrix(quaternion_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert a `[4]` or `[..., 4]` quaternion in `(w, x, y, z)` order to a rotation matrix."""

    q = quaternion_wxyz / torch.linalg.norm(quaternion_wxyz, dim=-1, keepdim=True).clamp_min(EPS)
    w, x, y, z = q.unbind(dim=-1)

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    matrix = torch.stack(
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ],
        dim=-1,
    )
    return matrix.reshape(*q.shape[:-1], 3, 3)


def transform_points_world_to_body(
    points_world: torch.Tensor,
    body_position_world: torch.Tensor,
    body_quaternion_wxyz: torch.Tensor,
) -> torch.Tensor:
    """Transform world-frame points to the current body frame."""

    if points_world.numel() == 0:
        return points_world.reshape(-1, 3)
    rotation_world_from_body = quaternion_wxyz_to_rotation_matrix(body_quaternion_wxyz)
    rotation_body_from_world = rotation_world_from_body.transpose(-1, -2)
    translated = points_world - body_position_world.unsqueeze(0)
    return translated @ rotation_body_from_world.transpose(-1, -2)


def transform_points_body_to_world(
    points_body: torch.Tensor,
    body_position_world: torch.Tensor,
    body_quaternion_wxyz: torch.Tensor,
) -> torch.Tensor:
    """Transform body-frame points into world coordinates."""

    if points_body.numel() == 0:
        return points_body.reshape(-1, 3)
    rotation_world_from_body = quaternion_wxyz_to_rotation_matrix(body_quaternion_wxyz)
    rotated = points_body @ rotation_world_from_body.transpose(-1, -2)
    return rotated + body_position_world.unsqueeze(0)


def rotate_vectors_body_to_world(
    vectors_body: torch.Tensor,
    body_quaternion_wxyz: torch.Tensor,
) -> torch.Tensor:
    """Rotate body-frame direction vectors into the world frame."""

    if vectors_body.numel() == 0:
        return vectors_body.reshape(-1, 3)
    rotation_world_from_body = quaternion_wxyz_to_rotation_matrix(body_quaternion_wxyz)
    return vectors_body @ rotation_world_from_body.transpose(-1, -2)


def rotate_vectors_world_to_body(
    vectors_world: torch.Tensor,
    body_quaternion_wxyz: torch.Tensor,
) -> torch.Tensor:
    """Rotate world-frame direction vectors into the current body frame."""

    if vectors_world.numel() == 0:
        return vectors_world.reshape(-1, 3)
    rotation_world_from_body = quaternion_wxyz_to_rotation_matrix(body_quaternion_wxyz)
    rotation_body_from_world = rotation_world_from_body.transpose(-1, -2)
    return vectors_world @ rotation_body_from_world.transpose(-1, -2)


def _nearest_point_gradient(
    flat_points: torch.Tensor,
    cloud_points: torch.Tensor,
    nearest_indices: torch.Tensor,
) -> torch.Tensor:
    nearest = cloud_points[nearest_indices]
    return torch.nn.functional.normalize(flat_points - nearest, dim=-1)


def _soft_knn_point_gradient(
    flat_points: torch.Tensor,
    cloud_points: torch.Tensor,
    distances_full: torch.Tensor,
    min_distances: torch.Tensor,
    gradient_knn: int,
    gradient_bandwidth: float,
    gradient_distance_scale: float,
) -> torch.Tensor:
    if cloud_points.shape[0] == 0:
        return torch.zeros_like(flat_points)

    knn = max(1, min(int(gradient_knn), int(cloud_points.shape[0])))
    if knn == 1:
        nearest_indices = distances_full.argmin(dim=-1)
        return _nearest_point_gradient(flat_points, cloud_points, nearest_indices)

    knn_distances, knn_indices = torch.topk(distances_full, k=knn, dim=-1, largest=False)
    neighbors = cloud_points[knn_indices]
    deltas = flat_points.unsqueeze(1) - neighbors
    directions = torch.nn.functional.normalize(deltas, dim=-1)

    bandwidth = min_distances.unsqueeze(-1) * float(gradient_distance_scale) + float(gradient_bandwidth)
    bandwidth = bandwidth.clamp_min(1.0e-4)
    logits = -(knn_distances - min_distances.unsqueeze(-1)) / bandwidth
    weights = torch.softmax(logits, dim=-1)

    blended = (weights.unsqueeze(-1) * directions).sum(dim=1)
    blended_norm = torch.linalg.norm(blended, dim=-1, keepdim=True)
    nearest_direction = directions[:, 0, :]
    fallback = torch.where(
        blended_norm > 1.0e-6,
        blended / blended_norm.clamp_min(1.0e-6),
        nearest_direction,
    )
    return fallback


def _plane_knn_point_gradient(
    flat_points: torch.Tensor,
    cloud_points: torch.Tensor,
    distances_full: torch.Tensor,
    min_distances: torch.Tensor,
    gradient_knn: int,
    gradient_bandwidth: float,
    gradient_distance_scale: float,
) -> torch.Tensor:
    if cloud_points.shape[0] == 0:
        return torch.zeros_like(flat_points)

    soft_gradient = _soft_knn_point_gradient(
        flat_points,
        cloud_points,
        distances_full,
        min_distances,
        gradient_knn=gradient_knn,
        gradient_bandwidth=gradient_bandwidth,
        gradient_distance_scale=gradient_distance_scale,
    )

    knn = max(3, min(int(gradient_knn), int(cloud_points.shape[0])))
    if knn < 3:
        return soft_gradient

    knn_distances, knn_indices = torch.topk(distances_full, k=knn, dim=-1, largest=False)
    neighbors = cloud_points[knn_indices]
    directions = torch.nn.functional.normalize(flat_points.unsqueeze(1) - neighbors, dim=-1)

    bandwidth = min_distances.unsqueeze(-1) * float(gradient_distance_scale) + float(gradient_bandwidth)
    bandwidth = bandwidth.clamp_min(1.0e-4)
    logits = -(knn_distances - min_distances.unsqueeze(-1)) / bandwidth
    weights = torch.softmax(logits, dim=-1)

    centroid = (weights.unsqueeze(-1) * neighbors).sum(dim=1)
    centered = neighbors - centroid.unsqueeze(1)
    weighted_centered = centered * torch.sqrt(weights.unsqueeze(-1).clamp_min(1.0e-8))
    covariance = weighted_centered.transpose(-1, -2) @ weighted_centered

    eigvals, eigvecs = torch.linalg.eigh(covariance)
    plane_normal = eigvecs[:, :, 0]
    nearest_direction = directions[:, 0, :]
    plane_normal = torch.where(
        (plane_normal * nearest_direction).sum(dim=-1, keepdim=True) < 0.0,
        -plane_normal,
        plane_normal,
    )

    # Favor the plane normal only when the local neighborhood is clearly planar.
    planarity = (eigvals[:, 1] - eigvals[:, 0]).clamp_min(0.0) / eigvals[:, 2].clamp_min(1.0e-6)
    planarity = planarity.clamp(0.0, 1.0).unsqueeze(-1)

    blended = planarity * plane_normal + (1.0 - planarity) * soft_gradient
    blended_norm = torch.linalg.norm(blended, dim=-1, keepdim=True)
    return torch.where(
        blended_norm > 1.0e-6,
        blended / blended_norm.clamp_min(1.0e-6),
        soft_gradient,
    )


def point_cloud_distance_and_grad(
    points: torch.Tensor,
    cloud_points: torch.Tensor,
    d_max: float,
    gradient_mode: str = "nearest",
    gradient_knn: int = 8,
    gradient_bandwidth: float = 0.08,
    gradient_distance_scale: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate unsigned distance and gradients from a teacher point cloud."""

    if cloud_points.numel() == 0:
        distances = torch.full((*points.shape[:-1], 1), d_max, dtype=points.dtype, device=points.device)
        gradients = torch.zeros_like(points)
        return distances, gradients

    flat_points = points.reshape(-1, 3)
    distances_full = torch.cdist(flat_points.unsqueeze(0), cloud_points.unsqueeze(0)).squeeze(0)
    min_distances, indices = distances_full.min(dim=-1)
    if gradient_mode == "nearest":
        gradients = _nearest_point_gradient(flat_points, cloud_points, indices)
    elif gradient_mode == "soft_knn":
        gradients = _soft_knn_point_gradient(
            flat_points,
            cloud_points,
            distances_full,
            min_distances,
            gradient_knn=gradient_knn,
            gradient_bandwidth=gradient_bandwidth,
            gradient_distance_scale=gradient_distance_scale,
        )
    elif gradient_mode == "plane_knn":
        gradients = _plane_knn_point_gradient(
            flat_points,
            cloud_points,
            distances_full,
            min_distances,
            gradient_knn=gradient_knn,
            gradient_bandwidth=gradient_bandwidth,
            gradient_distance_scale=gradient_distance_scale,
        )
    else:
        raise ValueError(f"Unsupported teacher gradient mode: {gradient_mode}")

    active = min_distances < d_max
    gradients = torch.where(active.unsqueeze(-1), gradients, torch.zeros_like(gradients))
    distances = min_distances.clamp(max=d_max).unsqueeze(-1)
    return distances.reshape(*points.shape[:-1], 1), gradients.reshape_as(points)


def project_body_cloud_to_range_image(
    cloud_points: torch.Tensor,
    height: int,
    width: int,
    hfov_rad: float,
    vfov_rad: float,
    max_range: float,
) -> torch.Tensor:
    """Project body-frame points into a sparse range image with nearest-depth z-buffering."""

    image = torch.zeros((height, width), dtype=torch.float32, device=cloud_points.device)
    if cloud_points.numel() == 0:
        return image.unsqueeze(0)

    ranges = torch.linalg.norm(cloud_points, dim=-1)
    u, v, valid = project_points_to_pixels(
        cloud_points,
        height=height,
        width=width,
        hfov_rad=hfov_rad,
        vfov_rad=vfov_rad,
    )
    valid = valid & torch.isfinite(ranges) & (ranges > 0.0) & (ranges <= max_range)
    if not bool(valid.any()):
        return image.unsqueeze(0)

    pixel_ids = (v[valid] * width + u[valid]).tolist()
    valid_ranges = ranges[valid].tolist()

    best_ranges: dict[int, float] = {}
    for pixel_id, depth in zip(pixel_ids, valid_ranges):
        previous = best_ranges.get(pixel_id)
        if previous is None or depth < previous:
            best_ranges[pixel_id] = depth

    if not best_ranges:
        return image.unsqueeze(0)

    linear = torch.tensor(list(best_ranges.keys()), dtype=torch.long, device=cloud_points.device)
    values = torch.tensor(list(best_ranges.values()), dtype=torch.float32, device=cloud_points.device)
    image.view(-1)[linear] = values
    return image.unsqueeze(0)
