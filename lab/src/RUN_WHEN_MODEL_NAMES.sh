#!/bin/sh
# usage: sh RUN_WHEN_MODEL_NAMES.sh /path/to/model_names.parquet
# Runs the three notebook parts that need model names in a real kernel (test split never exposed), then rebuilds the notebook.
# model_names.parquet = df[["model_a","model_b","prompt_group"]].to_parquet(..., index=False); row alignment is asserted.
set -e
export REPLAY_MODEL_NAMES="$1"; [ -f "$REPLAY_MODEL_NAMES" ] || { echo "model-name file not found"; exit 1; }
for s in s3d s4 bonusA; do python3 -W ignore replay.py spec_$s.json results/replay_$s.ipynb; done
python3 build_final.py
