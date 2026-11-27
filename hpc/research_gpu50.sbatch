#!/bin/bash
# DCASE2023 Task 2 GPU runs: E2, E3, E4, 50 epochs each.
#SBATCH --job-name=merl-gpu50
#SBATCH --array=0-4%1
#SBATCH --account=general
#SBATCH --qos=general
#SBATCH --gres=gpu:2g.48gb
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/gpu50_%A_%a.out
#SBATCH --error=logs/gpu50_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results models

configs=(
  configs/research_extension/E0_gpu50.yaml
  configs/research_extension/E1_gpu50.yaml
  configs/research_extension/E2_gpu50.yaml
  configs/research_extension/E3_gpu50.yaml
  configs/research_extension/E4_gpu50.yaml
)
config="${configs[$SLURM_ARRAY_TASK_ID]}"
echo "START config=${config} host=$(hostname) job=${SLURM_JOB_ID}"
/scratch/${USER}/msd-gpu-env/bin/python main.py --conf-path "${config}"
echo "END config=${config} job=${SLURM_JOB_ID}"
