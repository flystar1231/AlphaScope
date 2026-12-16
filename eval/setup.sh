#!/usr/bin/env bash
# Set up the AlphaScope evaluator independently of the video generators.
set -euo pipefail

usage() {
  echo "Usage: bash eval/setup.sh cpu"
  echo "       bash eval/setup.sh gpu [--download-models]"
  echo "Set PYTHON_BIN to select a Python interpreter on first setup."
}

mode="${1:-cpu}"
case "$mode" in
  -h|--help) usage; exit 0 ;;
  cpu|gpu) ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )) && [[ $# != 2 || "$mode" != gpu || "$2" != --download-models ]]; then
  usage >&2
  exit 2
fi
if [[ "$mode" == gpu && "$(uname -sm)" != "Linux x86_64" ]]; then
  echo "GPU setup requires Linux x86_64. Use cpu for the five alpha metrics." >&2
  exit 1
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
env_dir="work/envs/eval-$mode"
python="$env_dir/bin/python"
unset PYTHONPATH PYTHONHOME

if [[ ! -f "$env_dir/pyvenv.cfg" ]]; then
  candidates=(python3 python3.10 python3.11 python3.12)
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    candidates=("$PYTHON_BIN")
  fi
  for base in "${candidates[@]}"; do
    minor=$("$base" -c 'import ensurepip, sys, venv; print(sys.version_info.minor)' 2>/dev/null) || continue
    (( minor >= 10 )) || continue
    if [[ "$mode" == gpu ]] && (( minor > 12 )); then continue; fi
    echo "Creating $env_dir with $base ($("$base" --version))"
    "$base" -m venv "$env_dir"
    break
  done
  if [[ ! -f "$env_dir/pyvenv.cfg" ]]; then
    echo "Set PYTHON_BIN to Python with venv and pip (CPU 3.10+, GPU 3.10–3.12)." >&2
    exit 1
  fi
fi
export PIP_REQUIRE_VIRTUALENV=1
"$python" -m pip install --upgrade pip
if [[ "$mode" == cpu ]]; then
  "$python" -m pip install -r eval/requirements-cpu.txt
else
  "$python" -m pip install -r eval/requirements.txt
  # VBench pins transformers 4.33.2, which predates Qwen3-VL.
  "$python" -m pip install --no-deps vbench==0.1.5
fi

"$python" - "$mode" <<'PY'
import sys
import cv2, imageio.v3, imageio_ffmpeg, numpy, scipy, yaml
from PIL import Image

if sys.argv[1] == "gpu":
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from transformers.video_utils import VideoMetadata
    from vbench import VBench, aesthetic_quality, motion_smoothness, temporal_flickering

    if torch.version.cuda is None:
        sys.exit("PyTorch has no CUDA support. Check your pip package index.")
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name())
    else:
        print("CUDA is unavailable. Run the full evaluation on a GPU node.", file=sys.stderr)
PY
"$python" eval/metric/evaluate.py --help >/dev/null

if [[ "${2:-}" == --download-models ]]; then
  "$python" eval/metric/models/download_models.py --all
fi
echo "Activate from the repository root: source $env_dir/bin/activate"
