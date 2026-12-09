#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
PIP_CACHE_DIR="${ROOT}/.cache/pip"
export PIP_CACHE_DIR

mkdir -p "${ROOT}/runtime/alphavae" "${ROOT}/runtime/omnialpha" "${PIP_CACHE_DIR}"

"${PYTHON_BIN}" -m pip install --upgrade --no-cache-dir --no-deps --target "${ROOT}/runtime/alphavae" \
  diffusers==0.33.1 \
  transformers==4.51.1 \
  tokenizers==0.21.1 \
  accelerate==1.10.1 \
  peft==0.17.1 \
  huggingface-hub==0.35.3 \
  safetensors==0.6.2 \
  sentencepiece==0.2.1 \
  ftfy==6.3.1
touch "${ROOT}/runtime/alphavae/.complete"

"${PYTHON_BIN}" -m pip install --upgrade --no-cache-dir --no-deps --target "${ROOT}/runtime/omnialpha" \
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

# Keep the shared alphavbench conda environment unchanged. Its flash-attn build
# lacks private symbols required by OmniAlpha's pinned Diffusers revision, so
# this isolated overlay deliberately falls back to PyTorch SDPA.
if ! grep -q '_CAN_USE_FLASH_ATTN = False' \
  "${ROOT}/runtime/omnialpha/diffusers/models/attention_dispatch.py"; then
  patch -d "${ROOT}/runtime/omnialpha" -p1 < \
    "${ROOT}/patches/omnialpha-disable-flash-attn.patch"
fi
touch "${ROOT}/runtime/omnialpha/.complete"
