#!/bin/bash
# Generic GPU job on STF's gpu-l40 partition (not preemptible). Runs whatever command you pass.
# Usage: sbatch fm_eval/slurm/gpu.sbatch python fm_eval/train_raw_nn.py ...
#SBATCH --job-name=sleep-gpu
#SBATCH --account=stf
#SBATCH --partition=gpu-l40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=fm_eval/logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH=/gscratch/stf/yehong/envs/sleepfm/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname)  start $(date)"; nvidia-smi -L
"$@"
echo "done $(date)"
