#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image


T2I_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = T2I_ROOT.parents[1]
UPSTREAM = PROJECT_ROOT / "work/upstream"
for path in (T2I_ROOT, Path(__file__).resolve().parent,
             UPSTREAM / "LayerDiffuse", UPSTREAM / "LayerDiffuseAttention"):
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
from attention_adapter import apply_layerdiffuse_attention  # noqa: E402


DEFAULT_NEGATIVE_PROMPT = (
    "text, watermark, logo, low quality, worst quality, blurry, deformed, distorted, "
    "extra limbs, bad anatomy, cropped, out of frame"
)


def parse_args() -> argparse.Namespace:
    root = PROJECT_ROOT / "work/checkpoints/LayerDiffuse"
    parser = argparse.ArgumentParser(description="Generate AlphaScope RGBA images with LayerDiffuse-SD1.5.")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data/static120/prompts.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "work/native/static120/LayerDiffuse")
    parser.add_argument("--base-model", type=Path, default=root / "stable-diffusion-v1-5")
    parser.add_argument(
        "--dreambooth-checkpoint",
        type=Path,
        default=root / "realisticVisionV60B1_v51VAE.safetensors",
        help="SD1.5 DreamBooth checkpoint used by the original LD+AD configuration.",
    )
    parser.add_argument("--attention-weights", type=Path, default=root / "layer_sd15_transparent_attn.safetensors")
    parser.add_argument("--decoder-weights", type=Path, default=root / "layer_sd15_vae_transparent_decoder.safetensors")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-inference-steps", type=int, default=25)
    parser.add_argument("--guidance-scale", type=float, default=8.0)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--decoder-augmented", action="store_true")
    return parser.parse_args()


def load_pipeline(args: argparse.Namespace):
    from lib_layerdiffuse.vae import TransparentVAEDecoder
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint, convert_ldm_vae_checkpoint
    from safetensors.torch import load_file as load_safetensors

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    device = torch.device(args.device)
    pipeline = StableDiffusionPipeline.from_pretrained(
        str(args.base_model),
        torch_dtype=dtype,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    dreambooth_state = load_safetensors(str(args.dreambooth_checkpoint), device="cpu")
    vae_state = convert_ldm_vae_checkpoint(dreambooth_state, dict(pipeline.vae.config))
    vae_missing, vae_unexpected = pipeline.vae.load_state_dict(vae_state, strict=False)
    unet_state = convert_ldm_unet_checkpoint(dreambooth_state, dict(pipeline.unet.config))
    unet_missing, unet_unexpected = pipeline.unet.load_state_dict(unet_state, strict=False)
    if vae_unexpected or unet_unexpected:
        raise RuntimeError(
            "Unexpected RealisticVision checkpoint keys after conversion: "
            f"vae={vae_unexpected}, unet={unet_unexpected}"
        )
    del dreambooth_state, vae_state, unet_state
    # Match LD+AD's inference-v3.yaml so that removing AnimateDiff is the only
    # material pipeline change in this image-only baseline.
    pipeline.scheduler = DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="linear",
        steps_offset=1,
        clip_sample=False,
    )
    patched = apply_layerdiffuse_attention(pipeline.unet, args.attention_weights)
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=False)
    decoder = TransparentVAEDecoder(str(args.decoder_weights), dtype=dtype).to(device).eval()
    load_info = {
        "vae_missing_keys": list(vae_missing),
        "unet_missing_keys": list(unet_missing),
    }
    return pipeline, decoder, patched, load_info


@torch.no_grad()
def generate(args: argparse.Namespace, pipeline, decoder, prompt: str) -> Image.Image:
    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
    result = pipeline(
        prompt=prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
        output_type="latent",
    )
    latent = result.images
    decoded_latent = latent / pipeline.vae.config.scaling_factor
    decoded = pipeline.vae.decode(decoded_latent, return_dict=False)[0]
    pixel = (decoded / 2 + 0.5).clamp(0, 1)
    decode = decoder.estimate_augmented if args.decoder_augmented else decoder.estimate_single_pass
    decoded_rgba = decode(pixel.to(decoder.dtype), decoded_latent.to(decoder.dtype)).clamp(0, 1)
    alpha = decoded_rgba[:, :1]
    rgb = decoded_rgba[:, 1:]
    rgba = torch.cat([rgb, alpha], dim=1)[0].movedim(0, -1).float().cpu().numpy()
    return Image.fromarray((rgba.clip(0, 1) * 255).round().astype(np.uint8), mode="RGBA")


def main() -> int:
    args = parse_args()
    require_paths([
        UPSTREAM / "LayerDiffuse/lib_layerdiffuse/vae.py",
        UPSTREAM / "LayerDiffuseAttention/lib_layerdiffusion/attention_sharing.py",
        args.csv,
        args.base_model,
        args.dreambooth_checkpoint,
        args.attention_weights,
        args.decoder_weights,
    ])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.jsonl"
    records = select_records(read_prompt_csv(args.csv), start_index=args.start_index, limit=args.limit)
    pipeline, decoder, patched, load_info = load_pipeline(args)
    append_event(manifest, {
        "event": "model_loaded",
        "model": "LayerDiffuse",
        "patched_attention_layers": patched,
        "dreambooth_checkpoint": str(args.dreambooth_checkpoint),
        **load_info,
    })
    failures = 0
    for record in records:
        png_path, _ = output_paths(args.output_dir, record.prompt_id)
        if not args.overwrite and valid_rgba_png(png_path):
            append_event(manifest, {"event": "skipped", "prompt_id": record.prompt_id})
            continue
        started = time.perf_counter()
        try:
            image = generate(args, pipeline, decoder, record.prompt)
            elapsed = time.perf_counter() - started
            write_result(
                image=image,
                output_dir=args.output_dir,
                record=record,
                model_name="LayerDiffuse-SD1.5",
                elapsed_seconds=elapsed,
                generation={
                    "height": args.height,
                    "width": args.width,
                    "num_inference_steps": args.num_inference_steps,
                    "guidance_scale": args.guidance_scale,
                    "negative_prompt": args.negative_prompt,
                    "seed": args.seed,
                    "decoder_augmented": args.decoder_augmented,
                    "scheduler": "DDIMScheduler-linear",
                    "latent_scaling_factor": float(pipeline.vae.config.scaling_factor),
                    "base_model": str(args.base_model),
                    "dreambooth_checkpoint": str(args.dreambooth_checkpoint),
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
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
