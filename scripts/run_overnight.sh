#!/usr/bin/env bash
# Runs the models one after another (two models at once thrash memory on a 16 GB machine).
# Separate run dirs per model group; every step is resumable (re-run the script to continue).
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
mkdir -p results/logs
.venv/bin/sensoreval run -c configs/baselines.yaml >> results/logs/baselines.log 2>&1
.venv/bin/sensoreval run -c configs/local_qwen.yaml --name local_qwen_3b -m hf/Qwen2.5-3B-Instruct --no-judge \
  >> results/logs/local_qwen_3b.log 2>&1
.venv/bin/sensoreval run -c configs/local_qwen.yaml --name local_qwen_small \
  -m hf/Qwen2.5-1.5B-Instruct -m hf/Qwen2.5-0.5B-Instruct --no-judge >> results/logs/local_qwen_small.log 2>&1
