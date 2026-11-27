#!/usr/bin/env bash
# Run the full protocol on ONE GPU, sequentially (resumable; rerun after interruption).
# For several GPUs, see scripts/run_sharded.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/full.yaml}
mkdir -p logs
python -m tests.test_equivalence --n_tokens 100 2>&1 | tee logs/equivalence.log
python -m tests.test_syncpool 2>&1 | tee logs/syncpool_test.log
python scripts/collect_env.py
for EXP in exp1 exp3 exp4 exp5; do
  python -m experiments.run --config "$CONFIG" --exp "$EXP" 2>&1 | tee -a "logs/${EXP}.log"
done
python -m analysis.aggregate
python -m analysis.security
python -m analysis.plots
