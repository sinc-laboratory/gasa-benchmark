#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
python3 scripts/00_build_run_manifest.py "$@"
