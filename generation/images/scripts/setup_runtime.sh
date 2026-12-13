#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(cd "$ROOT/../.." && pwd)/work"
PYTHON_BIN="${PYTHON_BIN:-python}"
model="${1:-all}"
case "$model" in
  AlphaVAE|OmniAlpha|all) ;;
  *) echo "Usage: $0 [AlphaVAE|OmniAlpha]" >&2; exit 2 ;;
esac

if [[ "$model" != OmniAlpha ]]; then
  "${PYTHON_BIN}" -m pip install --upgrade --no-cache-dir --no-deps --target "${WORK}/runtime/alphavae" \
    diffusers==0.33.1 \
    transformers==4.51.1 \
    tokenizers==0.21.1 \
    accelerate==1.10.1 \
    peft==0.17.1 \
    huggingface-hub==0.35.3 \
    safetensors==0.6.2 \
    sentencepiece==0.2.1 \
    ftfy==6.3.1
  touch "${WORK}/runtime/alphavae/.complete"
fi

if [[ "$model" != AlphaVAE ]]; then
  "${PYTHON_BIN}" -m pip install --upgrade --no-cache-dir --no-deps --target "${WORK}/runtime/omnialpha" \
    'git+https://github.com/huggingface/diffusers.git@4c723d8ec318b5fd266afaf14ba37afdefc967df' \
    transformers==4.57.1 \
    tokenizers==0.22.1 \
    accelerate==1.10.1 \
    peft==0.17.1 \
    huggingface-hub==0.35.3 \
    safetensors==0.6.2 \
    sentencepiece==0.2.1 \
    pillow==11.3.0 \
    ftfy==6.3.1

  # Use PyTorch SDPA for the pinned OmniAlpha Diffusers revision.
  if ! grep -q '_CAN_USE_FLASH_ATTN = False' \
    "${WORK}/runtime/omnialpha/diffusers/models/attention_dispatch.py"; then
    patch -d "${WORK}/runtime/omnialpha" -p1 < \
      "${ROOT}/patches/omnialpha-disable-flash-attn.patch"
  fi
  touch "${WORK}/runtime/omnialpha/.complete"
fi
