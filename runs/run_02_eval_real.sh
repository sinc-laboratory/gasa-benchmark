#!/bin/bash
#SBATCH --job-name=gasa_eval_real
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=logs/eval_real_%j.log
#SBATCH --error=logs/eval_real_%j.err

set -euo pipefail
: "${MODEL:?set MODEL, e.g. sbatch --export=ALL,MODEL=tangoflux runs/run_02_eval_real.sh}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
conda activate qwen3-omni-env
cd "$SLURM_SUBMIT_DIR"
python3 scripts/02_evaluate_benchmark.py --mode real --model "$MODEL" "$@"
