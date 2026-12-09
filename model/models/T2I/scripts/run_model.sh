#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 MODEL GPU [additional run_benchmark.py arguments...]" >&2
  exit 2
fi

MODEL="$1"
GPU="$2"
shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON_BIN:-python}"
if [[ -n "${PROMPT_CSV:-}" ]]; then
  set -- --csv "${PROMPT_CSV}" "$@"
fi
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${ROOT}/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

case "${MODEL}" in
  LayerDiffuse)
    exec "${PYTHON}" "${ROOT}/LayerDiffuse/run_benchmark.py" "$@"
    ;;
  AlphaVAE)
    export PYTHONPATH="${ROOT}/runtime/alphavae:${PYTHONPATH:-}"
    exec "${PYTHON}" "${ROOT}/AlphaVAE/run_benchmark.py" "$@"
    ;;
  OmniAlpha)
    export PYTHONPATH="${ROOT}/runtime/omnialpha:${PYTHONPATH:-}"
    exec "${PYTHON}" "${ROOT}/OmniAlpha/run_benchmark.py" "$@"
    ;;
  *)
    echo "Unknown model: ${MODEL}" >&2
    exit 2
    ;;
esac
