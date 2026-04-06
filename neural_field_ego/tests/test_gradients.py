from __future__ import annotations

import unittest

import torch

from src.models.neural_field import NeuralDistanceField
from src.planner_adapter.obstacle_cost import AnalyticSphereFieldProvider, ObstacleCostAdapter


class GradientTests(unittest.TestCase):
    def test_query_with_grad_shapes(self) -> None:
        torch.manual_seed(7)
        model = NeuralDistanceField(latent_dim=128, pe_num_frequencies=4, hidden_dim=64, num_layers=4, d_max=2.0)
        obs = torch.randn(2, 1, 32, 64)
        points = torch.randn(2, 20, 3)
        latent = model.encode(obs)
        distances, grads, supports = model.query_with_grad(latent, points)

        self.assertEqual(distances.shape, (2, 20, 1))
        self.assertEqual(grads.shape, (2, 20, 3))
        self.assertEqual(supports.shape, (2, 20, 1))
        self.assertFalse(torch.isnan(grads).any())
        self.assertGreater(float(grads.abs().sum().item()), 0.0)
        self.assertTrue(torch.all((supports >= 0.0) & (supports <= 1.0)))

    def test_planner_adapter_outputs(self) -> None:
        obs = torch.full((1, 1, 32, 64), 2.0)
        centers = torch.tensor([[1.5, 0.2, 0.0]], dtype=torch.float32)
        radii = torch.tensor([0.4], dtype=torch.float32)
        provider = AnalyticSphereFieldProvider(centers, radii, d_max=2.0)
        adapter = ObstacleCostAdapter(provider, safe_margin=0.5)

        traj = torch.zeros(1, 10, 3)
        traj[0, :, 0] = torch.linspace(0.2, 2.5, 10)
        result = adapter.evaluate(obs, traj)

        self.assertEqual(result.distances.shape, (1, 10, 1))
        self.assertEqual(result.gradients.shape, (1, 10, 3))
        self.assertEqual(result.supports.shape, (1, 10, 1))
        self.assertEqual(result.pointwise_gradients.shape, (1, 10, 3))
        self.assertTrue(torch.isfinite(result.cost))


if __name__ == "__main__":
    unittest.main()
