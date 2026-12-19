#!/usr/bin/env bash
set -euo pipefail

python -m smriti.train.eval_video \
  --checkpoint checkpoints/video_classifier/best.pt \
  --splits-dir data/splits \
  --output-dir docs/eval_artifacts

python scripts/run_compression_bench.py \
  --test-csv data/splits/test_clips.csv \
  --out-root data/processed/compression_bench \
  --profile balanced
