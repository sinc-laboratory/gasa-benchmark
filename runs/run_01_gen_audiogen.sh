#!/bin/bash
#SBATCH --job-name=gasa_gen_audiogen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gen_audiogen_%j.log
#SBATCH --error=logs/gen_audiogen_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
conda activate audiocraft-env
cd "$SLURM_SUBMIT_DIR"

python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('facebook/audiogen-medium', 'state_dict.bin', local_files_only=True)" \
    || { echo "audiogen weights not found in the HF cache"; exit 2; }

python3 scripts/01_generate_audio.py --model audiogen "$@"
