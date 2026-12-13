#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(cd "$ROOT/../.." && pwd)/work"
PYTHON="${PYTHON_BIN:-python}"
DOWNLOADER="${ROOT}/scripts/download_hf_snapshot.py"

model="${1:-all}"
case "$model" in
  AlphaVAE|OmniAlpha|all) ;;
  *) echo "Usage: $0 [AlphaVAE|OmniAlpha]" >&2; exit 2 ;;
esac

if [[ "$model" != OmniAlpha ]]; then
  "${PYTHON}" "${DOWNLOADER}" o0o0o00o0/AlphaVAE "${WORK}/checkpoints/AlphaVAE" \
    --revision 243b8a40878be799f3924894a3b90090d26b861d \
    --include 'finetune_VAE/*' \
    --workers 2
fi

if [[ "$model" != AlphaVAE ]]; then
  "${PYTHON}" "${DOWNLOADER}" Longin-Yu/OmniAlpha "${WORK}/checkpoints/OmniAlpha" \
    --revision 7c1abfaaa09fefb862624865cf64440d2aacc05a \
    --include 'vae_rgba/*' \
    --include 'rl/*' \
    --workers 3

  "${PYTHON}" "${DOWNLOADER}" Qwen/Qwen-Image-Edit-2509 "${WORK}/checkpoints/Qwen-Image-Edit-2509" \
    --revision d3968ef930e841f4c73640fb8afa3b306a78167e \
    --exclude '*.bin' \
    --exclude '*.onnx' \
    --exclude '*.msgpack' \
    --exclude '*.h5' \
    --exclude '*.ot' \
    --workers 4
fi
