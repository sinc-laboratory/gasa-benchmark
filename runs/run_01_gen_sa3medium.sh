#!/bin/bash
#SBATCH --job-name=gasa_gen_sa3medium
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/gen_sa3medium_%j.log
#SBATCH --error=logs/gen_sa3medium_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
conda activate stableaudio3-env
cd "$SLURM_SUBMIT_DIR"
MAN="data/manifest/manifest_prompts_sa3_prefixed.jsonl"
case " $* " in *" --manifest "*) MAN="";; esac
if [ -n "$MAN" ] && [ ! -f "$MAN" ]; then
  echo "missing $MAN: python3 scripts/make_prefixed_manifest_sa3.py --manifest data/manifest/manifest_prompts.jsonl --out $MAN"
  exit 1
fi
python3 scripts/01_generate_audio_sa3.py --model sa3medium ${MAN:+--manifest "$MAN"} "$@"
