#!/bin/bash
set -euo pipefail

TAG="${SEED_TAG:-s1}"
MODELS="${MODELS:-tangoflux tango2 audioldm2 audiogen magnet ezaudio audiox stableaudio mmaudio}"
EXTRA=""
[ "${SMOKE:-0}" = "1" ] && EXTRA="--limit 5"

for m in $MODELS ${SA3_MODELS:-sa3sfx sa3medium}; do
  sbatch "runs/run_01_gen_${m}.sh" \
    --seed-tag "$TAG" --outdir "${PWD}/audio_${TAG}/${m}" $EXTRA
done
squeue --me
