#!/bin/bash
# CPU job on Hyak's checkpoint partition (preemptible; --requeue restarts it).
# Confirm the account/partition names first with: hyakalloc  and  sinfo -s
#SBATCH --job-name=dreamt-cpu
#SBATCH --account=stf
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=fm_eval/logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# activate your env here, e.g.:  source ~/miniconda3/bin/activate sleep
echo "host $(hostname)  start $(date)"
"$@"
echo "done $(date)"
