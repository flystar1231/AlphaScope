#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: bash setup.sh benchmark [--gpu [--download-models]]
       bash setup.sh reproduce [--gpu [--download-models]] [--generator MODEL]

benchmark    Normalize and score your own videos.
reproduce    Also rebuild the paper's figures and refit the TSA head.

--gpu              Enable all ten metrics (default: five alpha metrics).
--download-models  Download the Qwen3-VL and VBench weights for GPU scoring.
--generator MODEL  Create a separate Python 3.10 environment for one baseline.
                   Video: TransPixeler, LayerFlow, Wan-Alpha
                   Image: LayerDiffuse, AlphaVAE, OmniAlpha
HELP
}

fail() { echo "$1" >&2; exit 2; }

profile=${1:-}
case "$profile" in
  benchmark) name=eval ;;
  reproduce) name=reproduce ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
shift

device=cpu
download=false
generator=
while (( $# )); do
  case "$1" in
    --gpu) device=gpu ;;
    --download-models) download=true ;;
    --generator)
      [[ "$profile" == reproduce ]] || fail "Only reproduce accepts --generator."
      [[ -z "$generator" ]] || fail "Set up one generator at a time."
      generator=${2:-}
      case "$generator" in
        TransPixeler|LayerDiffuse|AlphaVAE|OmniAlpha) requirements=generation/requirements.txt ;;
        LayerFlow) requirements=generation/requirements-layerflow.txt ;;
        Wan-Alpha) requirements=generation/requirements-wan.txt ;;
        *) fail "Specify one generator listed in bash setup.sh --help." ;;
      esac
      shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown option: $1. See bash setup.sh --help." ;;
  esac
  shift
done
if $download && [[ "$device" != gpu ]]; then
  fail "--download-models requires --gpu."
fi
if [[ "$device" == gpu || -n "$generator" ]]; then
  [[ "$(uname -sm)" == "Linux x86_64" ]] || fail "GPU scoring and generation require Linux x86_64."
fi
if [[ "$generator" == OmniAlpha ]]; then
  command -v patch >/dev/null || fail "Install patch before setting up OmniAlpha."
fi

cd "$(dirname "${BASH_SOURCE[0]}")"
unset PYTHONPATH PYTHONHOME
export PIP_REQUIRE_VIRTUALENV=1

# Keep separate interpreters for scoring, paper analysis and each generator.
create_env() {
  local dir=$1 minor_max=$2 base minor
  local candidates=(python3 python3.10 python3.11 python3.12)
  if [[ -f "$dir/pyvenv.cfg" ]]; then
    candidates=("$dir/bin/python")
  elif [[ -n "${PYTHON_BIN:-}" ]]; then
    candidates=("$PYTHON_BIN")
  fi
  for base in "${candidates[@]}"; do
    minor=$("$base" -c 'import ensurepip, sys, venv; print(sys.version_info.minor)' 2>/dev/null) || continue
    (( minor >= 10 && (minor_max == 0 || minor <= minor_max) )) || continue
    if [[ ! -f "$dir/pyvenv.cfg" ]]; then
      echo "Creating $dir with $base ($("$base" --version))"
      "$base" -m venv "$dir"
    fi
    "$dir/bin/python" -m pip install --upgrade pip
    return
  done
  fail "No compatible Python with venv and pip for $dir. Set PYTHON_BIN=python3.10."
}

env_dir="work/envs/$name-$device"
python="$env_dir/bin/python"
minor_max=0
if [[ "$device" == gpu || "$profile" == reproduce ]]; then minor_max=12; fi
create_env "$env_dir" "$minor_max"

deps=(-r eval/requirements-cpu.txt)
if [[ "$device" == gpu ]]; then deps=(-r eval/requirements.txt); fi
if [[ "$profile" == reproduce ]]; then deps+=(-r analysis/requirements.txt); fi
"$python" -m pip install "${deps[@]}"
if [[ "$device" == gpu ]]; then
  # VBench pins transformers 4.33.2, which predates Qwen3-VL.
  "$python" -m pip install --no-deps vbench==0.1.5
fi

"$python" - "$device" "$profile" <<'PY'
import sys
import cv2, imageio.v3, imageio_ffmpeg, numpy, scipy, yaml
from PIL import Image

if sys.argv[2] == "reproduce":
    import matplotlib
    from scipy.optimize import minimize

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
if $download; then
  "$python" eval/metric/models/download_models.py --all
fi

if [[ -n "$generator" ]]; then
  # Video generators require a different Transformers version from Qwen3-VL.
  gen_dir="work/envs/generation/$generator"
  create_env "$gen_dir" 10
  gen_python="$gen_dir/bin/python"
  "$gen_python" -m pip install setuptools==80.9.0 wheel
  "$gen_python" -m pip install -r "$requirements"
  if [[ "$generator" == Wan-Alpha ]]; then
    "$gen_python" -m pip install --no-build-isolation flash-attn==2.6.3
  fi
  # AlphaVAE loads its pipeline directly from Diffusers.
  if [[ "$generator" != AlphaVAE ]]; then
    "$gen_python" generation/setup_models.py "$generator"
  fi
  if [[ "$generator" == AlphaVAE || "$generator" == OmniAlpha ]]; then
    PYTHON_BIN="$gen_python" bash generation/images/scripts/setup_runtime.sh "$generator"
  fi
  echo "Generate with $generator: source $gen_dir/bin/activate"
  echo "See the video or image guide in generation/ for the generator checkpoints."
fi
echo "Activate $profile from the repository root: source $env_dir/bin/activate"
