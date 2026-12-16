#!/usr/bin/env bash
# Keep the original CPU/GPU commands and their environment paths working.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "${1:-cpu}" in
  cpu) [[ $# -le 1 ]] && exec bash setup.sh benchmark ;;
  gpu) shift; exec bash setup.sh benchmark --gpu "$@" ;;
  -h|--help) exec bash setup.sh --help ;;
esac
echo "Usage: bash eval/setup.sh cpu | gpu [--download-models]" >&2
exit 2
