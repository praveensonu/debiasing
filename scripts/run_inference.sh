#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
  printf 'Usage: bash scripts/run_inference.sh DATASET.parquet [inference options]\n' >&2
  exit 2
fi

dataset=$1
shift
log=${INFERENCE_LOG:-outputs/snpo_v1/logs/inference.log}
mkdir -p -- "$(dirname -- "$log")"

nohup python -u scripts/infer_snpo.py --dataset-path "$dataset" "$@" \
  </dev/null >>"$log" 2>&1 &
printf 'Inference launched with PID %s. Log: %s\n' "$!" "$log"
