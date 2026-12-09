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
if str(T2I_ROOT) not in sys.path:
    sys.path.insert(0, str(T2I_ROOT))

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
    parser = argparse.ArgumentParser(description="Generate AlphaVBench RGBA images with AlphaVAE-T2I.")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "eval/prompt/rgba_image_transfer_v1.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "model/output/native/T2I/AlphaVAE")
    parser.add_argument("--base-model", type=Path, default=T2I_ROOT / "shared" / "FLUX.1-dev")
    parser.add_argument("--vae-model", type=Path, default=root / "weights" / "finetune_VAE")
    parser.add_argument("--lora-path", type=Path, default=root / "weights" / "finetune_VAE" / "finetune_diffusion")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-failures", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument(
        "--gpu-reserve-mib",
        type=int,
        default=12288,
        help="Reserve CUDA memory between generations so external free-GPU schedulers do not race this job.",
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
    from diffusers import AutoencoderKL, FluxPipeline

    vae = AutoencoderKL.from_pretrained(str(args.vae_model), torch_dtype=torch.bfloat16, local_files_only=True)
    pipeline = FluxPipeline.from_pretrained(
        str(args.base_model),
        torch_dtype=torch.bfloat16,
        vae=vae,
        local_files_only=True,
    )
    pipeline.load_lora_weights(
        str(args.lora_path),
        weight_name="pytorch_lora_weights.safetensors",
    )
    if args.cpu_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to(args.device)
    return pipeline


@torch.no_grad()
def generate(args: argparse.Namespace, pipeline, prompt: str):
    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
    return pipeline(
        prompt=prompt,
        prompt_2=prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        max_sequence_length=args.max_sequence_length,
        generator=generator,
    ).images[0]


def main() -> int:
    args = parse_args()
    require_paths([args.csv, args.base_model, args.vae_model, args.lora_path])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.jsonl"
    records = select_records(read_prompt_csv(args.csv), start_index=args.start_index, limit=args.limit)
    gpu_reservation = reserve_gpu(args)
    pipeline = load_pipeline(args)
    append_event(manifest, {"event": "model_loaded", "model": "AlphaVAE-T2I"})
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
            image = generate(args, pipeline, record.prompt)
            elapsed = time.perf_counter() - started
            gpu_reservation = reserve_gpu(args)
            write_result(
                image=image,
                output_dir=args.output_dir,
                record=record,
                model_name="AlphaVAE-T2I",
                elapsed_seconds=elapsed,
                generation={
                    "height": args.height,
                    "width": args.width,
                    "num_inference_steps": args.num_inference_steps,
                    "guidance_scale": args.guidance_scale,
                    "max_sequence_length": args.max_sequence_length,
                    "seed": args.seed,
                    "cpu_offload": args.cpu_offload,
                    "gpu_reserve_mib": args.gpu_reserve_mib,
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
