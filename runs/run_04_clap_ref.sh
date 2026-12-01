#!/bin/bash
#SBATCH --job-name=gasa_clap_ref
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/clap_ref_%j.log
#SBATCH --error=logs/clap_ref_%j.err

set -euo pipefail
: "${MODEL:?set MODEL, e.g. sbatch --export=ALL,MODEL=tangoflux runs/run_04_clap_ref.sh}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
conda activate clap-eval
cd "$SLURM_SUBMIT_DIR"
python3 scripts/04_clap_own_set.py --model "$MODEL" \
  --manifest data/manifest_ref/manifest_prompts_ref.jsonl \
  --audio-root "audio_ref/${MODEL}" \
  --out "scores/clap_ref_set/${MODEL}_clap.jsonl" "$@"
