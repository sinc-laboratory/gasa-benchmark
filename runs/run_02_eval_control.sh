#!/bin/bash
#SBATCH --job-name=gasa_eval_control
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --output=logs/eval_control_%j.log
#SBATCH --error=logs/eval_control_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
conda activate qwen3-omni-env
cd "$SLURM_SUBMIT_DIR"
python3 scripts/02_evaluate_benchmark.py --mode gaussian_noise "$@"
