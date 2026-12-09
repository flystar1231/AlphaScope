#!/usr/bin/env python3
"""Run a bundled RGBA image adapter with explicit prompt and output paths."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("LayerDiffuse", "AlphaVAE", "OmniAlpha"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--prompt-csv", type=Path, default=root / "eval/prompt/rgba_image_transfer_v1.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    output = args.output_dir or root / "model/output/native/T2I" / args.model
    command = ["bash", str(root / "model/models/T2I/scripts/run_model.sh"), args.model, args.gpu,
               "--csv", str(args.prompt_csv.resolve()), "--output-dir", str(output.resolve()), *extra]
    if not args.prompt_csv.is_file():
        parser.error(f"Missing prompt CSV: {args.prompt_csv}")
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    env = dict(os.environ, PYTHON_BIN=os.environ.get("PYTHON_BIN", sys.executable))
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
