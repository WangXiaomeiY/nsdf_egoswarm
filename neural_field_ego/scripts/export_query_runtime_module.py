#!/home/wxm/miniconda3/envs/sdf/bin/python

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn


NEURAL_FIELD_ROOT = Path(__file__).resolve().parents[1]
if str(NEURAL_FIELD_ROOT) not in sys.path:
    sys.path.insert(0, str(NEURAL_FIELD_ROOT))

from src.models.neural_field import build_model_from_checkpoint  # noqa: E402
from src.utils.io import load_checkpoint, load_yaml  # noqa: E402


class QueryRuntimeModule(nn.Module):
    """Query-only runtime wrapper: latent + body-frame points -> distance/support."""

    def __init__(self, positional_encoding: nn.Module, query_network: nn.Module) -> None:
        super().__init__()
        self.positional_encoding = positional_encoding
        self.query_network = query_network

    def forward(self, latent: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded_points = self.positional_encoding(points)
        return self.query_network(latent, encoded_points)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export query-only runtime module for bspline_opt.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained field checkpoint (.pt).")
    parser.add_argument("--config", default="", help="Optional YAML config if checkpoint lacks embedded config.")
    parser.add_argument("--output", required=True, help="Output TorchScript module path (.pt).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    if "config" in checkpoint:
        config = checkpoint["config"]
    elif args.config:
        config = load_yaml(args.config)
    else:
        raise ValueError("checkpoint did not contain config and --config was not provided")

    model, legacy_mode = build_model_from_checkpoint(checkpoint, config)
    if legacy_mode:
        raise RuntimeError("Legacy checkpoints are not supported for query runtime export.")

    runtime_module = QueryRuntimeModule(model.positional_encoding, model.query_network).eval()
    latent_dim = int(model.latent_dim)

    example_latent = torch.zeros(1, latent_dim, dtype=torch.float32)
    example_points = torch.zeros(1, 8, 3, dtype=torch.float32)
    scripted = torch.jit.script(runtime_module)
    scripted(example_latent, example_points)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output_path))
    print(f"exported query runtime module to {output_path}")


if __name__ == "__main__":
    main()
