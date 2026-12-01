#!/bin/bash
set -euo pipefail

MANIFEST="data/manifest_ref/manifest_prompts_ref.jsonl"
[ -f "$MANIFEST" ] || { echo "missing $MANIFEST (run 05 first)"; exit 1; }

MODELS="${MODELS:-tangoflux tango2 audioldm2 audiogen magnet ezaudio audiox stableaudio mmaudio}"
EXTRA=""
[ "${SMOKE:-0}" = "1" ] && EXTRA="--limit 5"

for m in $MODELS; do
  sbatch "runs/run_01_gen_${m}.sh" \
    --manifest "$MANIFEST" --outdir "${PWD}/audio_ref/${m}" $EXTRA
done
SA3_MANIFEST="data/manifest_ref/manifest_prompts_ref_sa3_prefixed.jsonl"
[ -f "$SA3_MANIFEST" ] || python3 scripts/make_prefixed_manifest_sa3.py --manifest "$MANIFEST" --out "$SA3_MANIFEST"
for m in ${SA3_MODELS:-sa3sfx sa3medium}; do
  sbatch "runs/run_01_gen_${m}.sh" \
    --manifest "$SA3_MANIFEST" --outdir "${PWD}/audio_ref/${m}" $EXTRA
done
squeue --me
