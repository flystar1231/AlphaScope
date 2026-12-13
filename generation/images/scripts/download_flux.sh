#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(cd "$ROOT/../.." && pwd)/work"
PYTHON="${PYTHON_BIN:-python}"

"${PYTHON}" "${ROOT}/scripts/download_hf_snapshot.py" \
  black-forest-labs/FLUX.1-dev "${WORK}/checkpoints/FLUX.1-dev" \
  --revision 3de623fc3c33e44ffbe2bad470d0f45bccf2eb21 \
  --exclude 'flux1-dev.safetensors' \
  --exclude 'ae.safetensors' \
  --exclude '*.jpg' \
  --workers 4
