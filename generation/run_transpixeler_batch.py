#!/usr/bin/env python3
"""Generate an AlphaScope prompt shard with one persistent TransPixeler pipeline."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from rgba_output import cleanup_tmp_outputs, output_complete, output_paths, write_standard_rgba_output


REPO_ROOT = Path(__file__).resolve().parents[1]

JSON_COLUMNS = {"target_objects", "object_alpha_binding", "intended_metrics"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transpixeler-root", type=Path, default=REPO_ROOT / "work/upstream/TransPixeler")
    parser.add_argument("--model-path", type=Path, default=REPO_ROOT / "work/checkpoints/CogVideoX-5b")
    parser.add_argument(
        "--lora-path",
        type=Path,
        default=REPO_ROOT / "work/checkpoints/TransPixeler/cogvideox_rgba_lora.safetensors",
    )
    parser.add_argument("--prompt-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--fixed-seed-per-prompt", action="store_true",
                        help="Restart the random generator at the supplied seed for each prompt.")
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not (args.transpixeler_root / "CogVideoX/pipeline_rgba.py").is_file():
        parser.error("Run python generation/setup_models.py TransPixeler or set --transpixeler-root")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    for path in (args.transpixeler_root, args.model_path, args.lora_path, args.prompt_csv):
        if not path.exists():
            parser.error(f"path does not exist: {path}")
    return args


def parse_metadata(row: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in row.items():
        text = (value or "").strip()
        if key in JSON_COLUMNS and text:
            try:
                result[key] = json.loads(text)
                continue
            except json.JSONDecodeError:
                pass
        if text.lower() == "true":
            result[key] = True
        elif text.lower() == "false":
            result[key] = False
        else:
            result[key] = value
    return result


def read_tasks(path: Path, num_shards: int, shard_index: int) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    tasks = []
    for index, row in enumerate(rows):
        if index % num_shards != shard_index:
            continue
        tasks.append(
            {
                "global_index": index,
                "prompt_id": row["prompt_id"].strip(),
                "prompt": row["prompt"].strip(),
                "metadata": parse_metadata(row),
            }
        )
    if not tasks:
        raise ValueError(f"No prompts selected for shard {shard_index}/{num_shards}")
    return tasks


def append_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    args = parse_args()
    import torch
    from diffusers import CogVideoXDPMScheduler
    from diffusers.utils import export_to_video

    cogvideo_dir = args.transpixeler_root.resolve() / "CogVideoX"
    if str(cogvideo_dir) not in sys.path:
        sys.path.insert(0, str(cogvideo_dir))

    from pipeline_rgba import CogVideoXPipeline
    from rgba_utils import decode_latents, prepare_for_rgba_inference

    tasks = read_tasks(args.prompt_csv, args.num_shards, args.shard_index)[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    append_status(
        args.status_path,
        {
            "event": "worker_start",
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "prompt_count": len(tasks),
            "persistent_pipeline": True,
        },
    )

    pipe = CogVideoXPipeline.from_pretrained(str(args.model_path), torch_dtype=torch.bfloat16)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    if args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to("cuda")

    seq_length = 2 * (
        (args.height // pipe.vae_scale_factor_spatial // 2)
        * (args.width // pipe.vae_scale_factor_spatial // 2)
        * ((args.num_frames - 1) // pipe.vae_scale_factor_temporal + 1)
    )
    prepare_for_rgba_inference(
        pipe.transformer,
        rgba_weights_path=str(args.lora_path),
        device="cuda",
        dtype=torch.bfloat16,
        text_length=226,
        seq_length=seq_length,
    )

    failures = 0
    for local_index, task in enumerate(tasks, start=1):
        prompt_id = task["prompt_id"]
        paths = output_paths(args.output_dir, prompt_id)
        if args.skip_existing and output_complete(args.output_dir, prompt_id, args.num_frames, True):
            append_status(args.status_path, {"event": "skipped", "prompt_id": prompt_id})
            continue

        started = time.monotonic()
        append_status(
            args.status_path,
            {"event": "task_start", "prompt_id": prompt_id, "local_index": local_index},
        )
        try:
            seed = args.base_seed if args.fixed_seed_per_prompt else args.base_seed + task["global_index"]
            generator = torch.Generator(device="cuda").manual_seed(seed)
            frames_latents = pipe(
                prompt=task["prompt"],
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                output_type="latent",
                use_dynamic_cfg=True,
                generator=generator,
            ).frames
            latents_rgb, latents_alpha = frames_latents.chunk(2, dim=1)
            frames_rgb = decode_latents(pipe, latents_rgb)
            frames_alpha = decode_latents(pipe, latents_alpha)
            rgb_video = np.asarray(frames_rgb[0], dtype=np.float32)
            alpha_video = np.max(np.asarray(frames_alpha[0], dtype=np.float32), axis=-1, keepdims=True)

            record = write_standard_rgba_output(
                output_dir=args.output_dir,
                prompt_id=prompt_id,
                model_name="TransPixeler",
                prompt_metadata=task["metadata"],
                generation_metadata={
                    "seed": seed,
                    "guidance_scale": args.guidance_scale,
                    "num_inference_steps": args.num_inference_steps,
                    "num_frames": args.num_frames,
                    "height": args.height,
                    "width": args.width,
                    "fps": args.fps,
                    "cpu_offload": args.cpu_offload,
                    "persistent_pipeline": True,
                    "shard_index": args.shard_index,
                    "num_shards": args.num_shards,
                },
                rgb_video=rgb_video,
                alpha_video=alpha_video,
                fps=args.fps,
                export_to_video=export_to_video,
            )
            append_status(
                args.status_path,
                {
                    "event": "generated",
                    "prompt_id": prompt_id,
                    "seconds": round(time.monotonic() - started, 3),
                    **record.generated_event(),
                },
            )
        except Exception as exc:
            failures += 1
            cleanup_tmp_outputs(paths)
            append_status(
                args.status_path,
                {
                    "event": "failed",
                    "prompt_id": prompt_id,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        finally:
            for name in ("frames_latents", "latents_rgb", "latents_alpha", "frames_rgb", "frames_alpha"):
                if name in locals():
                    del locals()[name]
            gc.collect()
            torch.cuda.empty_cache()

    append_status(args.status_path, {"event": "worker_done", "failures": failures})
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
