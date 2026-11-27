#!/usr/bin/env bash
# Split every experiment over N GPUs on one node: shard i runs on GPU i.
#   N=4 bash scripts/run_sharded.sh exp1
# Each shard writes its own *.shard{i}of{N}.jsonl.gz; analysis merges them.
# Keep N fixed for an experiment once started (shard files are keyed by N).
set -euo pipefail
cd "$(dirname "$0")/.."
EXP=${1:?usage: N=4 bash scripts/run_sharded.sh exp1|exp3|exp4|exp5}
N=${N:-4}
CONFIG=${CONFIG:-configs/full.yaml}
MODELS=${MODELS:-}
mkdir -p logs
for ((i=0; i<N; i++)); do
  CUDA_VISIBLE_DEVICES=$i nohup python -m experiments.run --config "$CONFIG" --exp "$EXP" \
      --shard "$i/$N" ${MODELS:+--models "$MODELS"} > "logs/${EXP}.shard${i}of${N}.log" 2>&1 &
done
wait
echo "done: $EXP"
