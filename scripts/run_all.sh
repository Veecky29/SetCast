#!/usr/bin/env bash
# Reproduce the SetCast experiments.
# Usage: bash scripts/run_all.sh [DATA_ROOT]
# Stages can be skipped with SKIP_MAIN=1, SKIP_ABLATION=1, SKIP_SENSORS=1, SKIP_EFFICIENCY=1.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
DATA_ROOT="${1:-${SETCAST_DATA_ROOT:-./datasets}}"
PY="${PYTHON:-python}"

"$PY" tests/test_setcast.py

if [ -z "${SKIP_MAIN:-}" ]; then
  "$PY" run_main.py --data_root "$DATA_ROOT" --out_dir results/main
fi
if [ -z "${SKIP_ABLATION:-}" ]; then
  "$PY" run_ablation.py --data_root "$DATA_ROOT" --main_dir results/main --out_dir results/ablation
fi
if [ -z "${SKIP_SENSORS:-}" ]; then
  "$PY" run_sensor_sets.py --data_root "$DATA_ROOT" --main_dir results/main --subset_dir results/sensor_subset
fi
if [ -z "${SKIP_EFFICIENCY:-}" ]; then
  "$PY" run_efficiency.py --data_root "$DATA_ROOT" --main_dir results/main
fi
