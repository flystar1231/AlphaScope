#!/usr/bin/env python3
"""Launch the bundled LayerFlow adapter from its required SAT working directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    vendor = root / "model/models/LayerFlow"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-csv", type=Path, default=root / "eval/prompt/rgba_bench_core_v1_6.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--fixed-seed-per-prompt", action="store_true",
                        help="Reset Python, NumPy, Torch and SAT sampling state before every prompt.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--model-config", type=Path, default=vendor / "sat/configs/cogvideox_2b_stage2_gen_rgba.yaml")
    parser.add_argument("--sampling-config", type=Path, default=vendor / "sat/configs/sft_stage2_gen_rgba_test.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without importing or loading the model.")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    for path in (args.prompt_csv, args.model_config, args.sampling_config):
        if not path.is_file():
            parser.error(f"Missing input file: {path}")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        str(vendor / "alphavbench/generate_alphavbench.py"),
        "--prompt_csv", str(args.prompt_csv.resolve()),
        "--output_dir", str(args.output_dir.resolve()),
        "--start_index", str(args.start_index), "--seed", str(args.seed),
        "--num_frames", str(args.num_frames), "--height", str(args.height),
        "--width", str(args.width), "--fps", str(args.fps),
        "--base", str(args.model_config.resolve()), str(args.sampling_config.resolve()),
    ]
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.fixed_seed_per_prompt:
        command.extend(["--per_prompt_seed", str(args.seed)])
    command.extend(extra)
    print(f"Working directory: {vendor / 'sat'}", flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    return subprocess.call(command, cwd=vendor / "sat", env=env)


if __name__ == "__main__":
    raise SystemExit(main())
