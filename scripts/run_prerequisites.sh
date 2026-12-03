#!/usr/bin/env bash
# Milestone 0 prerequisites: generate data + train/evaluate Champion v1.0 (Ridge).
set -euo pipefail
python include/ml/load_data.py --output-dir data --seed 42
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge \
  --output-path artifacts/champion/model.joblib --seed 42
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib \
  --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json \
  --model-version 1.0.0 --model-family Ridge --seed 42
