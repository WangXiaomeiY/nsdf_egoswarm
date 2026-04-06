from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.datasets.field_dataset import FieldDataset, field_collate_fn
from src.datasets.sampling import sample_path_corridor, sample_query_points
from src.models.neural_field import NeuralDistanceField
from src.utils.geometry import (
    project_body_cloud_to_range_image,
    transform_points_body_to_world,
    transform_points_world_to_body,
)


class ShapeTests(unittest.TestCase):
    def test_model_shapes(self) -> None:
        model = NeuralDistanceField(latent_dim=128, pe_num_frequencies=6, hidden_dim=64, num_layers=4, d_max=2.0)
        obs = torch.randn(2, 1, 64, 256)
        points = torch.randn(2, 32, 3)

        latent = model.encode(obs)
        distances = model.query(latent, points)

        self.assertEqual(latent.shape, (2, 128))
        self.assertEqual(distances.shape, (2, 32, 1))

    def test_sampling_shape(self) -> None:
        obs = torch.full((1, 32, 64), 2.0)
        points = sample_query_points(obs, num_points=128, hfov_rad=1.57, vfov_rad=0.8)
        self.assertEqual(points.shape, (128, 3))

    def test_path_corridor_sampling_shape(self) -> None:
        path = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.2, 0.1],
                [2.0, 0.1, 0.2],
            ],
            dtype=torch.float32,
        )
        points = sample_path_corridor(path, num_points=96, lateral_radius=0.3, vertical_radius=0.2)
        self.assertEqual(points.shape, (96, 3))
        self.assertTrue(torch.isfinite(points).all())

    def test_dataset_and_collate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sample = {
                "obs": torch.randn(1, 16, 32),
                "query_points": torch.randn(24, 3),
                "target_distance": torch.rand(24, 1),
                "valid_mask": torch.ones(24, 1),
            }
            torch.save(sample, root / "sample_00000.pt")
            dataset = FieldDataset(root)
            batch = field_collate_fn([dataset[0], dataset[0]])
            self.assertEqual(batch["obs"].shape, (2, 1, 16, 32))
            self.assertEqual(batch["query_points"].shape, (2, 24, 3))
            self.assertEqual(batch["target_grad"].shape, (2, 24, 3))

    def test_project_cloud_to_range_image_shape(self) -> None:
        cloud = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [1.5, 0.2, 0.1],
                [2.0, -0.4, 0.2],
            ],
            dtype=torch.float32,
        )
        obs = project_body_cloud_to_range_image(
            cloud_points=cloud,
            height=32,
            width=64,
            hfov_rad=1.57,
            vfov_rad=0.8,
            max_range=5.0,
        )
        self.assertEqual(obs.shape, (1, 32, 64))
        self.assertTrue(torch.isfinite(obs).all())

    def test_body_world_transform_roundtrip(self) -> None:
        points_body = torch.tensor([[1.0, 0.2, -0.1], [2.0, -0.3, 0.4]], dtype=torch.float32)
        body_position = torch.tensor([0.5, -1.0, 0.2], dtype=torch.float32)
        body_quaternion = torch.tensor([0.9238795, 0.0, 0.0, 0.3826834], dtype=torch.float32)
        points_world = transform_points_body_to_world(points_body, body_position, body_quaternion)
        recovered = transform_points_world_to_body(points_world, body_position, body_quaternion)
        self.assertTrue(torch.allclose(points_body, recovered, atol=1.0e-4))


if __name__ == "__main__":
    unittest.main()
