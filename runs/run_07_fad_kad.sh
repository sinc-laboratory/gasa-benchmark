#!/bin/bash
#SBATCH --job-name=gasa_fad_kad
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/fad_kad_%j.log
#SBATCH --error=logs/fad_kad_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
conda activate kadtk-env
cd "$SLURM_SUBMIT_DIR"

EMB="panns-wavegram-logmel"
REF="audio_ref/real"
OUT="scores/fad_kad"
MODELS="${MODELS:-tangoflux tango2 audioldm2 audiogen magnet ezaudio audiox stableaudio mmaudio sa3sfx sa3medium}"

[ -d "$REF" ] || { echo "missing reference dir $REF (run 06 first)"; exit 1; }
mkdir -p "$OUT"

for m in $MODELS; do
  tgt="audio_ref/${m}"
  [ -d "$tgt" ] || { echo "missing target dir $tgt"; exit 1; }
  echo "=== $m KAD ==="
  kadtk "$EMB" "$REF" "$tgt" --csv "${OUT}/${m}_kad.csv"
  echo "=== $m FAD ==="
  kadtk "$EMB" "$REF" "$tgt" --fad --csv "${OUT}/${m}_fad.csv"
done
echo "finished: models=[$MODELS] out=${OUT}"
