#!/usr/bin/env bash
set -euo pipefail

python -m src.eval.eval_offline --config "${1:-configs/eval.yaml}"

