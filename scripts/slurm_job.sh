#!/usr/bin/env bash
# Slurm array template: one array task = one shard on one GPU.
#   sbatch --array=0-3 --export=ALL,EXP=exp1,N=4 scripts/slurm_job.sh
#SBATCH --job-name=pss-stego
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# source activate pss   # <- activate your environment here
python -m experiments.run --config "${CONFIG:-configs/full.yaml}" --exp "$EXP" \
    --shard "${SLURM_ARRAY_TASK_ID}/${N}" ${MODELS:+--models "$MODELS"}
