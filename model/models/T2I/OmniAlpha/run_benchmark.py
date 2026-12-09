#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

import torch


T2I_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = T2I_ROOT.parents[2]
REPO_ROOT = Path(__file__).resolve().parent / "repo"
for path in (T2I_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common.benchmark_io import (  # noqa: E402
    append_event,
    output_paths,
    read_prompt_csv,
    require_paths,
    select_records,
    valid_rgba_png,
    write_result,
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate AlphaVBench RGBA images with OmniAlpha-T2I.")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "eval/prompt/rgba_image_transfer_v1.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "model/output/native/T2I/OmniAlpha")
    parser.add_argument("--base-model", type=Path, default=T2I_ROOT / "shared" / "Qwen-Image-Edit-2509")
    parser.add_argument("--vae-model", type=Path, default=root / "weights" / "vae_rgba")
    parser.add_argument("--lora-path", type=Path, default=root / "weights" / "rl" / "pytorch_lora_weights.safetensors")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-failures", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--prompt-prefix", default="Generate a transparent-background RGBA image. ")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--gpu-reserve-mib",
        type=int,
        default=12288,
        help="Reserve CUDA memory while CPU-loading so external free-GPU schedulers do not race this job.",
    )
    return parser.parse_args()


def reserve_gpu(args: argparse.Namespace):
    if args.gpu_reserve_mib <= 0:
        return None
    return torch.empty(
        args.gpu_reserve_mib * 1024 * 1024,
        dtype=torch.uint8,
        device=args.device,
    )


def load_pipeline(args: argparse.Namespace):
    from alpha.pipelines.qwen_image_edit import CustomQwenImageEditPlusPipeline
    from alpha.vae.modeling import load_vae_from_local_dir

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    vae = load_vae_from_local_dir(str(args.vae_model)).to(dtype=dtype)
    pipeline = CustomQwenImageEditPlusPipeline.from_pretrained(
        str(args.base_model),
        vae=vae,
        torch_dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    pipeline.load_lora_weights(
        str(args.lora_path.parent),
        weight_name=args.lora_path.name,
    )
    if args.cpu_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to(args.device, dtype)
    return pipeline


@torch.no_grad()
def generate(args: argparse.Namespace, pipeline, prompt: str):
    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
    effective_prompt = args.prompt_prefix + prompt
    image = pipeline(
        prompt=effective_prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.num_inference_steps,
        height=args.height,
        width=args.width,
        true_cfg_scale=args.true_cfg_scale,
        generator=generator,
        num_images_per_prompt=1,
        frames=1,
    ).images[0]
    return image, effective_prompt


def main() -> int:
    args = parse_args()
    require_paths([args.csv, REPO_ROOT, args.base_model, args.vae_model, args.lora_path])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.jsonl"
    records = select_records(read_prompt_csv(args.csv), start_index=args.start_index, limit=args.limit)
    gpu_reservation = reserve_gpu(args)
    pipeline = load_pipeline(args)
    append_event(manifest, {"event": "model_loaded", "model": "OmniAlpha-T2I-RL"})
    del gpu_reservation
    gpu_reservation = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    failures = 0
    for record in records:
        png_path, _ = output_paths(args.output_dir, record.prompt_id)
        if not args.overwrite and valid_rgba_png(png_path):
            append_event(manifest, {"event": "skipped", "prompt_id": record.prompt_id})
            continue
        del gpu_reservation
        gpu_reservation = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        started = time.perf_counter()
        try:
            image, effective_prompt = generate(args, pipeline, record.prompt)
            elapsed = time.perf_counter() - started
            gpu_reservation = reserve_gpu(args)
            write_result(
                image=image,
                output_dir=args.output_dir,
                record=record,
                model_name="OmniAlpha-T2I-RL",
                elapsed_seconds=elapsed,
                generation={
                    "effective_prompt": effective_prompt,
                    "height": args.height,
                    "width": args.width,
                    "num_inference_steps": args.num_inference_steps,
                    "true_cfg_scale": args.true_cfg_scale,
                    "negative_prompt": args.negative_prompt,
                    "seed": args.seed,
                    "cpu_offload": args.cpu_offload,
                    "gpu_reserve_mib": args.gpu_reserve_mib,
                    "lora_variant": "rl",
                    "base_model": str(args.base_model),
                    "vae_model": str(args.vae_model),
                    "lora_path": str(args.lora_path),
                },
            )
            append_event(manifest, {"event": "completed", "prompt_id": record.prompt_id, "elapsed_seconds": elapsed})
        except Exception as error:
            failures += 1
            append_event(manifest, {
                "event": "failed",
                "prompt_id": record.prompt_id,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            })
            print(f"FAILED {record.prompt_id}: {error}", file=sys.stderr, flush=True)
            if failures >= args.max_failures:
                break
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
