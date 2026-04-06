#!/usr/bin/env bash
set -euo pipefail

python -m src.train.train_field --config "${1:-configs/train.yaml}"

