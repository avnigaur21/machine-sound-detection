#!/bin/bash
# Retry only the failed E3--E6 early-stopping experiments.
#SBATCH --job-name=merl-rem-early
#SBATCH --array=0-3%1
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:2g.48gb
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/all_early_remaining_%A_%a.out
#SBATCH --error=logs/all_early_remaining_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results models

configs=(
  configs/research_extension/all_E3_early.yaml
  configs/research_extension/all_E4_early.yaml
  configs/research_extension/all_E5_contrastive_early.yaml
  configs/research_extension/all_E6_stat_contrastive_early.yaml
)
config="${configs[$SLURM_ARRAY_TASK_ID]}"
echo "START config=${config} host=$(hostname) job=${SLURM_JOB_ID}"
/scratch/${USER}/msd-gpu-env/bin/python main.py --conf-path "${config}"
echo "END config=${config} job=${SLURM_JOB_ID}"
