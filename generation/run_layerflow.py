#!/usr/bin/env python3
"""Launch LayerFlow from SAT with local checkpoint paths."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def local_config(source: Path, directory: Path, paths: dict[str, Path]) -> Path:
    """Keep upstream sampling parameters intact and only resolve checkpoint paths."""
    text = source.read_text(encoding="utf-8")
    for key, path in paths.items():
        if text.count(key) != 1:
            raise ValueError(f"Unexpected LayerFlow config {source}. Cannot locate {key}")
        field = key.split(":", 1)[0]
        text = text.replace(key, f"{field}: {json.dumps(str(path.resolve()))}")
    target = directory / source.name
    target.write_text(text, encoding="utf-8")
    return target


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-csv", type=Path, default=root / "data/main150/prompts.csv")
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
    parser.add_argument("--layerflow-root", type=Path, default=root / "work/upstream/LayerFlow")
    parser.add_argument("--weights-dir", type=Path, default=root / "work/checkpoints/LayerFlow")
    parser.add_argument("--base-model", type=Path, help="Override the CogVideoX-2b-sat directory.")
    parser.add_argument("--model-config", type=Path, help="Use a custom model YAML unchanged.")
    parser.add_argument("--sampling-config", type=Path, help="Use a custom sampling YAML unchanged.")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without importing or loading the model.")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    sat = args.layerflow_root.resolve() / "sat"
    if not (sat / "diffusion_video.py").is_file():
        parser.error("Run python generation/setup_models.py LayerFlow or set --layerflow-root")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    base = args.base_model or args.weights_dir / "CogVideoX-2b-sat"
    checkpoint = args.weights_dir / "multi-layer-generation-rgba"
    inputs = [args.prompt_csv]
    if not args.dry_run:
        if args.model_config is None:
            inputs.extend([base / "t5-v1_1-xxl/config.json", base / "vae/3d-vae.pt"])
        if args.sampling_config is None:
            inputs.append(checkpoint / "1000/mp_rank_00_model_states.pt")
    for path in [*inputs, args.model_config, args.sampling_config]:
        if path is not None and not path.is_file():
            parser.error(f"Missing input file: {path}")

    with tempfile.TemporaryDirectory(prefix="layerflow-") as tmp:
        configs = sat / "configs"
        model = args.model_config or local_config(
            configs / "cogvideox_2b_stage2_gen_rgba.yaml", Path(tmp), {
                'model_dir: "../CogVideoX-2b-sat/t5-v1_1-xxl"': base / "t5-v1_1-xxl",
                'ckpt_path: "../CogVideoX-2b-sat/vae/3d-vae.pt"': base / "vae/3d-vae.pt",
            })
        sampling = args.sampling_config or local_config(
            configs / "sft_stage2_gen_rgba_test.yaml", Path(tmp), {
                'load: "ckpts_2b_lora/multi-layer-generation-rgba"': checkpoint,
                "save: ckpts_2b_lora": args.weights_dir,
            })
        return launch(args, extra, sat, model, sampling)


def launch(args, extra, sat, model, sampling) -> int:
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        str(Path(__file__).with_name("layerflow_adapter.py").resolve()),
        "--prompt_csv", str(args.prompt_csv.resolve()),
        "--output_dir", str(args.output_dir.resolve()),
        "--start_index", str(args.start_index), "--seed", str(args.seed),
        "--num_frames", str(args.num_frames), "--height", str(args.height),
        "--width", str(args.width), "--fps", str(args.fps),
        "--base", str(model.resolve()), str(sampling.resolve()),
    ]
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.fixed_seed_per_prompt:
        command.extend(["--per_prompt_seed", str(args.seed)])
    command.extend(extra)
    print(f"Working directory: {sat}", flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    return subprocess.call(command, cwd=sat, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
