#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON_BIN:-python}"
DOWNLOADER="${ROOT}/scripts/download_hf_snapshot.py"

"${PYTHON}" "${DOWNLOADER}" o0o0o00o0/AlphaVAE "${ROOT}/AlphaVAE/weights" \
  --revision 243b8a40878be799f3924894a3b90090d26b861d \
  --include 'finetune_VAE/*' \
  --workers 2

"${PYTHON}" "${DOWNLOADER}" Longin-Yu/OmniAlpha "${ROOT}/OmniAlpha/weights" \
  --revision 7c1abfaaa09fefb862624865cf64440d2aacc05a \
  --include 'vae_rgba/*' \
  --include 'rl/*' \
  --workers 3

"${PYTHON}" "${DOWNLOADER}" Qwen/Qwen-Image-Edit-2509 "${ROOT}/shared/Qwen-Image-Edit-2509" \
  --revision d3968ef930e841f4c73640fb8afa3b306a78167e \
  --exclude '*.bin' \
  --exclude '*.onnx' \
  --exclude '*.msgpack' \
  --exclude '*.h5' \
  --exclude '*.ot' \
  --workers 4
