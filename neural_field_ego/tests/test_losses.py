from __future__ import annotations

import unittest

import torch

from src.losses.field_losses import compute_field_losses, distance_loss, eikonal_loss, gradient_cosine_loss


class LossTests(unittest.TestCase):
    def test_individual_losses(self) -> None:
        pred_distance = torch.tensor([[[0.2], [0.5]]], dtype=torch.float32)
        target_distance = torch.tensor([[[0.0], [0.7]]], dtype=torch.float32)
        valid_mask = torch.ones_like(pred_distance)
        pred_grad = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32)
        target_grad = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32)

        d_loss = distance_loss(pred_distance, target_distance, valid_mask, near_surface_weight=3.0)
        e_loss = eikonal_loss(pred_grad, valid_mask)
        g_loss = gradient_cosine_loss(pred_grad, target_grad, valid_mask)

        self.assertTrue(torch.isfinite(d_loss))
        self.assertTrue(torch.isfinite(e_loss))
        self.assertTrue(torch.isfinite(g_loss))

    def test_combined_loss_dict(self) -> None:
        pred_distance = torch.rand(2, 16, 1)
        pred_grad = torch.nn.functional.normalize(torch.rand(2, 16, 3), dim=-1)
        target_distance = torch.rand(2, 16, 1)
        target_grad = torch.nn.functional.normalize(torch.rand(2, 16, 3), dim=-1)
        valid_mask = torch.ones(2, 16, 1)
        has_target_grad = torch.ones(2, 16, 1, dtype=torch.bool)
        target_support = torch.ones(2, 16, 1)
        known_mask = torch.ones(2, 16, 1, dtype=torch.bool)

        losses = compute_field_losses(
            pred_distance=pred_distance,
            pred_grad=pred_grad,
            target_distance=target_distance,
            valid_mask=valid_mask,
            target_grad=target_grad,
            has_target_grad=has_target_grad,
            target_support=target_support,
            known_mask=known_mask,
            lambda_d=1.0,
            lambda_e=0.1,
            lambda_g=0.2,
            near_surface_weight=3.0,
            near_surface_threshold=0.25,
            gradient_near_surface_weight=4.0,
            gradient_near_surface_threshold=0.25,
            gradient_high_support_weight=2.0,
            gradient_high_support_threshold=0.5,
        )

        self.assertIn("total", losses)
        self.assertFalse(torch.isnan(losses["total"]))

    def test_gradient_loss_supports_near_and_support_weighting(self) -> None:
        pred_grad = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
        target_grad = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
        valid_mask = torch.ones(1, 2, 1)
        has_target_grad = torch.ones(1, 2, 1, dtype=torch.bool)
        target_distance = torch.tensor([[[0.10], [0.80]]], dtype=torch.float32)
        target_support = torch.tensor([[[1.0], [0.0]]], dtype=torch.float32)
        known_mask = torch.ones(1, 2, 1, dtype=torch.bool)

        base = gradient_cosine_loss(
            pred_grad,
            target_grad,
            valid_mask,
            has_target_grad=has_target_grad,
            target_distance=target_distance,
            target_support=target_support,
            known_mask=known_mask,
        )
        boosted = gradient_cosine_loss(
            pred_grad,
            target_grad,
            valid_mask,
            has_target_grad=has_target_grad,
            target_distance=target_distance,
            target_support=target_support,
            known_mask=known_mask,
            near_surface_weight=4.0,
            near_surface_threshold=0.25,
            high_support_weight=3.0,
            high_support_threshold=0.5,
        )
        self.assertLessEqual(base.item(), boosted.item())


if __name__ == "__main__":
    unittest.main()
