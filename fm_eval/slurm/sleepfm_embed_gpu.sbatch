#!/bin/bash
# SleepFM embeddings on Hyak's checkpoint partition (preemptible; --requeue restarts it).
# Re-running is safe: generate_embeddings.py writes each 5 min chunk to a fixed slot, so a
# restarted job overwrites the same slots. Expect minutes of GPU time for ~100 nights.
# Confirm the account/partition names first with: hyakalloc  and  sinfo -s
#
# Usage: sbatch fm_eval/slurm/sleepfm_embed_gpu.sbatch <sleepfm_dir> <run_dir>
#SBATCH --job-name=sleepfm-embed
#SBATCH --account=stf
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=fm_eval/logs/%x_%j.out

set -euo pipefail
SLEEPFM_DIR=$1
RUN_DIR=$2
# activate the SleepFM env here, e.g.:  source ~/miniconda3/bin/activate sleepfm_env
echo "host $(hostname)  start $(date)"; nvidia-smi -L
cd "$SLEEPFM_DIR/sleepfm/pipeline"   # generate_embeddings.py imports with relative paths
python generate_embeddings.py \
  --model_path "$RUN_DIR" \
  --dataset_name dreamt \
  --channel_groups_path "$RUN_DIR/channel_groups_dreamt.json" \
  --split_path "$RUN_DIR/dataset_split.json" \
  --splits test --num_workers 4 --batch_size 16
echo "done $(date)"
