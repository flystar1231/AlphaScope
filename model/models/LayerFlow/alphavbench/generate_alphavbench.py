#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

LAYERFLOW_ROOT = Path(__file__).resolve().parents[1]
SAT_DIR = LAYERFLOW_ROOT / "sat"
if str(SAT_DIR) not in sys.path:
    sys.path.insert(0, str(SAT_DIR))

import numpy as np
import torch
import yaml

from arguments import get_args
from base_model import get_model
from diffusion_video import SATVideoDiffusionEngine
from model_io import load_checkpoint


ALPHAVBENCH_ROOT = LAYERFLOW_ROOT.parents[1] / "tools"
if str(ALPHAVBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ALPHAVBENCH_ROOT))

from alphavbench_output import cleanup_tmp_outputs, output_complete, output_paths, write_standard_rgba_output
from diffusers.utils import export_to_video


BACKGROUND_SUFFIX_RE = re.compile(r",?\s*isolated on (?:a )?transparent background\.?$", re.IGNORECASE)


def parse_custom_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--prompt_csv", required=True)
    parser.add_argument("--per_prompt_seed", type=int, default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--write_rgba_webm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--fg_prompt_template", default="{prompt_without_background}")
    parser.add_argument("--bg_prompt", default="a clean empty background")
    parser.add_argument("--bl_prompt_template", default="{prompt_without_background} on a clean empty background")
    parser.add_argument("--status_path", default=None)
    return parser.parse_known_args()


def read_prompt_tasks(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    tasks = []
    for index, row in enumerate(rows):
        task = dict(row)
        task["index"] = index
        task.setdefault("prompt_id", f"prompt_{index:06d}")
        task.setdefault("prompt", "")
        tasks.append(task)
    return tasks


def append_status(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def strip_background_suffix(prompt: str) -> str:
    stripped = BACKGROUND_SUFFIX_RE.sub("", prompt.strip()).strip()
    return stripped or prompt.strip()


def build_layer_texts(task: dict[str, Any], custom_args: argparse.Namespace) -> list[str]:
    prompt = task["prompt"].strip()
    prompt_without_background = strip_background_suffix(prompt)
    values = {
        "prompt": prompt,
        "prompt_without_background": prompt_without_background,
        "prompt_id": task["prompt_id"],
    }
    fg_prompt = custom_args.fg_prompt_template.format(**values)
    bg_prompt = custom_args.bg_prompt.format(**values) if "{" in custom_args.bg_prompt else custom_args.bg_prompt
    bl_prompt = custom_args.bl_prompt_template.format(**values)
    return [f"0, {fg_prompt}", f"1, {bg_prompt}", f"2, {bl_prompt}"]


def load_layerflow_model(args: argparse.Namespace) -> torch.nn.Module:
    model = get_model(args, SATVideoDiffusionEngine)

    root_folder = os.path.join(args.save, args.experiment_name)
    latest_path = os.path.join(root_folder, "latest")
    if os.path.exists(latest_path):
        with open(latest_path, "r", encoding="utf-8") as handle:
            latest_step = int(handle.read())
        args.load = root_folder
        args.mode = "pretrain"
        args.log_config[1]["args"]["specific_iteration"] = latest_step

    if args.load is not None:
        specific_iteration = args.log_config[1]["args"].get("specific_iteration")
        if specific_iteration is not None:
            args.iteration = load_checkpoint(model, args, specific_iteration=specific_iteration)
        else:
            args.iteration = load_checkpoint(model, args)
    else:
        args.iteration = 0

    model.eval()
    return model


def make_batch(
    *,
    task: dict[str, Any],
    custom_args: argparse.Namespace,
    device: torch.device | str,
) -> dict[str, Any]:
    total_layer_frames = custom_args.num_frames * 4
    mp4 = torch.zeros(
        (1, total_layer_frames, 3, custom_args.height, custom_args.width),
        dtype=torch.float32,
        device=device,
    )
    return {
        "mp4": mp4,
        "txt": build_layer_texts(task, custom_args),
        "load_tensors": torch.tensor([False], device=device),
        "num_frames": torch.tensor([custom_args.num_frames], dtype=torch.long, device=device),
        "fps": torch.tensor([custom_args.fps], dtype=torch.long, device=device),
        "scale": torch.tensor([0], dtype=torch.long, device=device),
    }


def direct_latent_shape(args: argparse.Namespace) -> tuple[int, int, int, int]:
    params = args.model_config.network_config.params
    latent_frames = (int(params.num_frames) - 1) // int(params.time_compressed_rate) + 1
    return (
        latent_frames,
        int(params.in_channels),
        int(params.latent_height),
        int(params.latent_width),
    )


def make_conditioning_batch(layer_texts: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    return {"txt": [[text] for text in layer_texts]}, {"txt": [[""] * len(layer_texts)]}


def decode_latents_serial(model: torch.nn.Module, latents: torch.Tensor) -> torch.Tensor:
    recons = []
    latent_frames = latents.shape[2]
    start_frame = 0
    while start_frame < latent_frames:
        if start_frame == 0:
            end_frame = min(3, latent_frames)
        else:
            end_frame = min(start_frame + 2, latent_frames)
        clear_fake_cp_cache = end_frame >= latent_frames
        recon = model.decode(
            latents[:, :, start_frame:end_frame].contiguous(),
            clear_fake_cp_cache=clear_fake_cp_cache,
        )
        recons.append(recon)
        start_frame = end_frame
    return torch.cat(recons, dim=2).to(torch.float32)


def generate_samples_direct(
    *,
    model: torch.nn.Module,
    args: argparse.Namespace,
    layer_texts: list[str],
    device: torch.device,
) -> torch.Tensor:
    model.to(device)
    batch, batch_uc = make_conditioning_batch(layer_texts)
    c, uc = model.conditioner.get_unconditional_conditioning(
        batch,
        batch_uc=batch_uc,
        force_uc_zero_embeddings=["txt"],
    )
    for key in c:
        if isinstance(c[key], torch.Tensor):
            c[key] = c[key].to(device)
            uc[key] = uc[key].to(device)

    samples_z = model.sample(
        c,
        uc=uc,
        batch_size=1,
        shape=direct_latent_shape(args),
    )
    samples_z = samples_z.permute(0, 2, 1, 3, 4).contiguous()

    del batch, batch_uc, c, uc
    gc.collect()
    torch.cuda.empty_cache()

    model.to("cpu")
    torch.cuda.empty_cache()
    first_stage_model = model.first_stage_model.to(device)
    latents = 1.0 / model.scale_factor * samples_z
    del samples_z
    recon = decode_latents_serial(first_stage_model, latents)
    print(
        json.dumps(
            {"event": "decoded_raw", "latent_frames": int(latents.shape[2]), "frames": int(recon.shape[2])},
            ensure_ascii=False,
        ),
        flush=True,
    )
    del latents
    first_stage_model.to("cpu")
    torch.cuda.empty_cache()
    return recon.permute(0, 2, 1, 3, 4).contiguous()


def split_rgba_from_samples(samples_raw: torch.Tensor, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    if samples_raw.shape[1] < num_frames * 2:
        raise ValueError(f"LayerFlow returned {samples_raw.shape[1]} frames; expected at least {num_frames * 2}.")
    sample = samples_raw[0, : num_frames * 4].detach().float().cpu()
    fg_raw = sample[:num_frames].permute(0, 2, 3, 1).numpy()
    alpha_raw = sample[num_frames : num_frames * 2].permute(0, 2, 3, 1).numpy()

    alpha = np.clip((alpha_raw.mean(axis=-1, keepdims=True) + 1.0) / 2.0, 0.0, 1.0)

    rgb_norm = np.zeros_like(fg_raw, dtype=np.float32)
    valid = alpha > (1.0 / 255.0)
    np.divide(fg_raw, np.maximum(alpha, 1.0 / 255.0), out=rgb_norm, where=np.repeat(valid, 3, axis=-1))
    rgb = np.clip((rgb_norm + 1.0) / 2.0, 0.0, 1.0)
    return rgb, alpha


def reset_prompt_seed(seed: int) -> None:
    """Restore the Python, NumPy, Torch and SAT states used by the three-seed study."""
    import random
    import sat.arguments as sat_args
    from sat import mpu

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    sat_args.set_random_seed(seed)
    if mpu.get_cuda_rng_tracker is not None:
        from deepspeed.runtime.activation_checkpointing.checkpointing import _MODEL_PARALLEL_RNG_TRACKER_NAME

        tracker = mpu.get_cuda_rng_tracker()
        tracker.reset()
        tracker.add(_MODEL_PARALLEL_RNG_TRACKER_NAME, seed + 2718 + mpu.get_model_parallel_rank())


def main() -> int:
    custom_args, args_list = parse_custom_args()
    args = get_args(args_list)
    args.log_config = []
    for config_path in args.base:
        with open(config_path, "r", encoding="utf-8") as handle:
            args.log_config.append(yaml.safe_load(handle))

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise NotImplementedError("This AlphaVBench adapter currently expects one process per GPU.")

    output_dir = Path(custom_args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = Path(custom_args.status_path).resolve() if custom_args.status_path else output_dir / "manifest_layerflow.jsonl"

    tasks = read_prompt_tasks(Path(custom_args.prompt_csv))
    tasks = tasks[custom_args.start_index :]
    if custom_args.limit is not None:
        tasks = tasks[: custom_args.limit]

    device = torch.device(args.device if isinstance(args.device, str) else f"cuda:{args.device}")
    model = load_layerflow_model(args)

    ready = {
        "event": "worker_ready",
        "tasks": len(tasks),
        "device": str(device),
        "model_iteration": int(getattr(args, "iteration", 0)),
    }
    print(json.dumps(ready, ensure_ascii=False), flush=True)
    append_status(status_path, ready)

    failures = 0
    for task in tasks:
        prompt_id = task["prompt_id"]
        paths = output_paths(output_dir, prompt_id)
        if not custom_args.overwrite and output_complete(
            output_dir, prompt_id, custom_args.num_frames, custom_args.write_rgba_webm
        ):
            event = {"event": "skipped", "prompt_id": prompt_id}
            print(json.dumps(event, ensure_ascii=False), flush=True)
            append_status(status_path, event)
            continue

        started_at = time.time()
        append_status(status_path, {"event": "task_start", "prompt_id": prompt_id, "index": task.get("index")})
        layer_texts = build_layer_texts(task, custom_args)
        try:
            if custom_args.per_prompt_seed is not None:
                reset_prompt_seed(custom_args.per_prompt_seed)
            gpu_autocast_kwargs = {
                "enabled": torch.is_autocast_enabled(),
                "dtype": torch.get_autocast_gpu_dtype(),
                "cache_enabled": torch.is_autocast_cache_enabled(),
            }
            with torch.no_grad(), torch.cuda.amp.autocast(**gpu_autocast_kwargs):
                samples = generate_samples_direct(
                    model=model,
                    args=args,
                    layer_texts=layer_texts,
                    device=device,
                )

            rgb_video, alpha_video = split_rgba_from_samples(samples, custom_args.num_frames)
            record = write_standard_rgba_output(
                output_dir=output_dir,
                prompt_id=prompt_id,
                model_name="LayerFlow",
                prompt_metadata=task,
                generation_metadata={
                    **({"seed": custom_args.per_prompt_seed} if custom_args.per_prompt_seed is not None else {}),
                    "fps": custom_args.fps,
                    "num_frames": custom_args.num_frames,
                    "height": custom_args.height,
                    "width": custom_args.width,
                    "model_iteration": int(getattr(args, "iteration", 0)),
                    "fg_prompt": layer_texts[0],
                    "bg_prompt": layer_texts[1],
                    "bl_prompt": layer_texts[2],
                    "sampling_path": "direct_latent_sample",
                    "latent_shape": direct_latent_shape(args),
                },
                rgb_video=rgb_video,
                alpha_video=alpha_video,
                fps=custom_args.fps,
                export_to_video=export_to_video,
                include_rgba_webm=custom_args.write_rgba_webm,
            )
            event = {"event": "generated", "seconds": round(time.time() - started_at, 2)}
            event.update(record.generated_event())
            print(json.dumps(event, ensure_ascii=False), flush=True)
            append_status(status_path, event)
        except Exception as exc:
            failures += 1
            cleanup_tmp_outputs(paths)
            traceback.print_exc()
            event = {
                "event": "failed",
                "prompt_id": prompt_id,
                "seconds": round(time.time() - started_at, 2),
                "error": repr(exc),
            }
            print(json.dumps(event, ensure_ascii=False), flush=True)
            append_status(status_path, event)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    done = {"event": "worker_done", "failures": failures}
    print(json.dumps(done, ensure_ascii=False), flush=True)
    append_status(status_path, done)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
