#!/bin/bash
#SBATCH --job-name=gasa_gen_stableaudio
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gen_stableaudio_%j.log
#SBATCH --error=logs/gen_stableaudio_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
conda activate stableaudio-env
cd "$SLURM_SUBMIT_DIR"
python3 scripts/01_generate_audio.py --model stableaudio "$@"
