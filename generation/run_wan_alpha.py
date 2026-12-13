#!/usr/bin/env python3
"""Generate RGBA videos with Wan-Alpha for AlphaScope."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

from rgba_output import output_complete, write_standard_rgba_output

CODE_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = CODE_ROOT / "work/checkpoints"
WAN = WEIGHTS / "Wan-Alpha"

JSON_COLUMNS = {"target_objects", "object_alpha_binding", "intended_metrics"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate RGBA videos with four-step Wan-Alpha inference."
    )
    parser.add_argument("--wan_repo", type=Path, default=CODE_ROOT / "work/upstream/Wan-Alpha")
    parser.add_argument("--csv_path", type=Path, required=True)
    parser.add_argument("--id_column", type=str, default="prompt_id")
    parser.add_argument("--prompt_column", type=str, default="prompt")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model_name", type=str, default="Wan-Alpha")
    parser.add_argument("--row_limit", "--limit", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--no_rgba_webm", action="store_true")

    parser.add_argument("--size", type=str, default="832*480")
    parser.add_argument("--frame_num", type=int, default=81)
    parser.add_argument("--ckpt_dir", type=Path, default=WEIGHTS / "Wan2.1-T2V-14B")
    parser.add_argument("--vae_lora_checkpoint", type=Path, default=WAN / "decoder.bin")
    parser.add_argument("--lora_path", type=Path, default=WAN / "t2v.safetensors")
    parser.add_argument("--lightx2v_path", type=Path, default=WAN / "Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors")
    parser.add_argument("--cache_path_mask", type=Path, default=WAN / "gauss_mask")
    parser.add_argument("--offload_model", type=str2bool, default=None)
    parser.add_argument("--ulysses_size", type=int, default=1)
    parser.add_argument("--ring_size", type=int, default=1)
    parser.add_argument("--t5_fsdp", action="store_true")
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument("--dit_fsdp", action="store_true")
    parser.add_argument("--fsdp_cpu_offload", type=str2bool, default=True)
    parser.add_argument("--lora_ratio", type=float, default=1.0)
    parser.add_argument("--lora_prefix", type=str, default="")
    parser.add_argument("--base_seed", type=int, default=-1)
    parser.add_argument("--sample_solver", type=str, default="unipc", choices=("unipc", "dpm++"))
    parser.add_argument("--sample_steps", type=int, default=4)
    parser.add_argument("--sample_shift", type=float, default=5.0)
    parser.add_argument("--sample_guide_scale", type=float, default=1.0)
    parser.add_argument("--alpha_shift_mean", type=float, default=0.05)
    parser.add_argument(
        "--n_prompt",
        type=str,
        default=(
            "色调艳丽，过曝，静态，细节模糊不清，字幕，画面，静止，整体发灰，最差质量，低质量，"
            "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
            "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
            "三条腿，背景人很多，倒着走"
        ),
    )

    args = parser.parse_args()
    validate_args(args)
    return args


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).lower()
    if lowered in {"yes", "true", "t", "y", "1"}:
        return True
    if lowered in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def validate_args(args: argparse.Namespace) -> None:
    if args.row_limit is not None and args.row_limit < 1:
        raise ValueError("--limit must be positive")
    if not (args.wan_repo / "wan/text2video_dora_lightx2v.py").is_file():
        raise FileNotFoundError("Run python generation/setup_models.py Wan-Alpha or set --wan_repo")
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1.")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard_index must be in [0, num_shards).")
    for path_name in (
        "wan_repo",
        "csv_path",
        "ckpt_dir",
        "vae_lora_checkpoint",
        "lora_path",
        "lightx2v_path",
        "cache_path_mask",
    ):
        path = getattr(args, path_name)
        if not path.exists():
            raise FileNotFoundError(f"{path_name} does not exist: {path}")
    if not args.ckpt_dir.is_dir():
        raise FileNotFoundError(f"ckpt_dir must be a directory: {args.ckpt_dir}")
    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(0, sys.maxsize)


def init_logging(rank: int) -> None:
    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(stream=sys.stdout)],
        )
    else:
        logging.basicConfig(level=logging.ERROR)


def load_prompt_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with args.csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {args.csv_path}")
        for column in (args.id_column, args.prompt_column):
            if column not in reader.fieldnames:
                raise ValueError(
                    f"Column '{column}' not found in {args.csv_path}. "
                    f"Available columns: {', '.join(reader.fieldnames)}"
                )

        for row_number, row in enumerate(reader, start=2):
            prompt_id = (row.get(args.id_column) or "").strip()
            prompt = (row.get(args.prompt_column) or "").strip()
            if not prompt_id:
                raise ValueError(f"Row {row_number} is missing '{args.id_column}'.")
            if not prompt:
                logging.warning("Skipping row %s because prompt is empty.", row_number)
                continue
            if len(rows) % args.num_shards == args.shard_index:
                rows.append(
                    {
                        "row_number": row_number,
                        "prompt_id": prompt_id,
                        "prompt": prompt,
                        "metadata": parse_prompt_metadata(row),
                    }
                )
            else:
                rows.append({"_other_shard": True})

    selected = [row for row in rows if not row.get("_other_shard")]
    if args.row_limit is not None:
        selected = selected[: args.row_limit]
    if not selected:
        raise ValueError("No prompt rows selected for this shard.")
    return selected


def parse_prompt_metadata(row: dict[str, str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key, value in row.items():
        if value is None:
            metadata[key] = value
            continue
        text = value.strip()
        if key in JSON_COLUMNS and text:
            try:
                metadata[key] = json.loads(text)
                continue
            except json.JSONDecodeError:
                pass
        if text.lower() == "true":
            metadata[key] = True
        elif text.lower() == "false":
            metadata[key] = False
        else:
            metadata[key] = value
    return metadata


def setup_wan_imports(wan_repo: Path) -> None:
    repo = wan_repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def tensor_to_rgb_video(video_fgr: Any) -> np.ndarray:
    import torch

    if not isinstance(video_fgr, torch.Tensor):
        video_fgr = torch.as_tensor(video_fgr)
    if video_fgr.ndim != 4 or video_fgr.shape[0] != 3:
        raise ValueError(f"Expected video_fgr shaped as [3, T, H, W], got {tuple(video_fgr.shape)}")
    rgb = video_fgr.detach().cpu().to(torch.float32).clamp(-1.0, 1.0)
    rgb = ((rgb + 1.0) / 2.0).permute(1, 2, 3, 0).numpy()
    return np.clip(rgb, 0.0, 1.0)


def tensor_to_alpha_video(video_pha: Any) -> np.ndarray:
    import torch

    # Wan-Alpha predicts a matte in [-1, 1] for each channel.
    matte = torch.as_tensor(video_pha)
    if matte.ndim != 4:
        raise ValueError(f"Expected [C, T, H, W] alpha, got {tuple(matte.shape)}")
    channels = matte.detach().cpu().float().clamp(-1, 1)
    return ((channels.mean(dim=0) + 1) / 2).clamp(0, 1).numpy()


def export_to_video(frames: Any, path: str, fps: int) -> None:
    import cv2
    import imageio

    frames_u8 = (np.clip(np.asarray(frames), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    writer = None
    try:
        writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
        for frame in frames_u8:
            writer.append_data(frame)
        writer.close()
        return
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if os.path.exists(path):
            os.remove(path)

    if frames_u8.size == 0:
        raise RuntimeError(f"Cannot save empty video: {path}")
    height, width = frames_u8[0].shape[:2]
    writer_cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        if not writer_cv.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter failed to open: {path}")
        for frame in frames_u8:
            writer_cv.write(frame[:, :, ::-1])
    finally:
        writer_cv.release()


def release_memory(*objects: Any) -> None:
    del objects
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run(args: argparse.Namespace) -> None:
    setup_wan_imports(args.wan_repo)

    import torch
    import torch.distributed as dist

    import wan
    from wan.configs import SIZE_CONFIGS, WAN_CONFIGS

    if args.dit_fsdp:
        from functools import partial
        from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
        import wan.text2video_dora_lightx2v as wan_t2v_module

        def shard_model_with_cpu_offload(
            model,
            device_id,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            process_group=None,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            sync_module_states=True,
        ):
            return FSDP(
                module=model,
                process_group=process_group,
                sharding_strategy=sharding_strategy,
                auto_wrap_policy=partial(
                    lambda_auto_wrap_policy,
                    lambda_fn=lambda module: module in model.blocks,
                ),
                mixed_precision=MixedPrecision(
                    param_dtype=param_dtype,
                    reduce_dtype=reduce_dtype,
                    buffer_dtype=buffer_dtype,
                ),
                cpu_offload=CPUOffload(offload_params=args.fsdp_cpu_offload),
                device_id=device_id,
                sync_module_states=sync_module_states,
            )

        wan_t2v_module.shard_model = shard_model_with_cpu_offload
        logging.info("FSDP CPU parameter offload: %s", args.fsdp_cpu_offload)

    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    init_logging(rank)

    rows = load_prompt_rows(args)
    if rank == 0:
        logging.info(
            "Loaded %s prompt(s) for shard %s/%s from %s.",
            len(rows),
            args.shard_index,
            args.num_shards,
            args.csv_path,
        )

    if args.offload_model is None:
        args.offload_model = False if world_size > 1 else True
        logging.info("offload_model is not specified, set to %s.", args.offload_model)

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )
    else:
        if args.t5_fsdp or args.dit_fsdp:
            raise ValueError("FSDP flags require distributed torchrun.")
        if args.ulysses_size > 1 or args.ring_size > 1:
            raise ValueError("Context parallelism requires distributed torchrun.")

    if args.ulysses_size > 1 or args.ring_size > 1:
        if args.ulysses_size * args.ring_size != world_size:
            raise ValueError("ulysses_size * ring_size must equal world_size.")
        from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel

        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=args.ring_size,
            ulysses_degree=args.ulysses_size,
        )

    cfg = WAN_CONFIGS["t2v-14B"]
    if args.ulysses_size > 1 and cfg.num_heads % args.ulysses_size != 0:
        raise ValueError(f"cfg.num_heads={cfg.num_heads} is not divisible by {args.ulysses_size}.")
    if args.size not in SIZE_CONFIGS:
        raise ValueError(f"Unsupported size '{args.size}'.")

    if dist.is_initialized():
        base_seed = [args.base_seed] if rank == 0 else [None]
        dist.broadcast_object_list(base_seed, src=0)
        args.base_seed = base_seed[0]

    logging.info("Generation job args: %s", args)
    logging.info("Generation model config: %s", cfg)
    logging.info("Creating Wan-Alpha pipeline.")
    wan_t2v = wan.WanT2V_dora_lightx2v(
        config=cfg,
        checkpoint_dir=str(args.ckpt_dir),
        vae_lora_checkpoint=str(args.vae_lora_checkpoint),
        lora_path=str(args.lora_path),
        lightx2v_path=str(args.lightx2v_path),
        lora_ratio=args.lora_ratio,
        device_id=local_rank,
        rank=rank,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
        t5_cpu=args.t5_cpu,
    )

    if args.dit_fsdp:
        # FSDP CPUOffload stages the local shards automatically around forward.
        # The upstream per-step `.to(cuda)` would defeat that policy and, after
        # the first sample, can materialize the full model on each GPU.
        import types

        def keep_fsdp_placement(module: Any, *unused_args: Any, **unused_kwargs: Any) -> Any:
            return module

        wan_t2v.model.to = types.MethodType(keep_fsdp_placement, wan_t2v.model)

    logging.info("Loading Gaussian mask from %s", args.cache_path_mask)
    cpu_mask = torch.load(args.cache_path_mask, weights_only=False, map_location="cpu")
    gauss_mask = torch.as_tensor(cpu_mask).to(wan_t2v.device, dtype=torch.bfloat16)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    include_rgba_webm = not args.no_rgba_webm
    for index, item in enumerate(rows, start=1):
        prompt_id = item["prompt_id"]
        if args.skip_existing and output_complete(
            args.output_dir,
            prompt_id,
            args.frame_num,
            require_rgba_webm=include_rgba_webm,
        ):
            if rank == 0:
                logging.info("[%s/%s] Skipping completed prompt_id=%s", index, len(rows), prompt_id)
            continue

        prompt = args.lora_prefix + item["prompt"]
        logging.info("[%s/%s] Generating prompt_id=%s row=%s", index, len(rows), prompt_id, item["row_number"])
        logging.info("Input prompt: %s", prompt)

        videos = None
        video_fgr = None
        video_pha = None
        try:
            videos = wan_t2v.generate_mask(
                args.alpha_shift_mean,
                gauss_mask,
                prompt,
                size=SIZE_CONFIGS[args.size],
                frame_num=args.frame_num,
                shift=args.sample_shift,
                sample_solver=args.sample_solver,
                sampling_steps=args.sample_steps,
                guide_scale=args.sample_guide_scale,
                seed=args.base_seed,
                n_prompt=args.n_prompt,
                offload_model=args.offload_model,
            )
            if rank == 0:
                video_fgr, video_pha = videos
                rgb_video = tensor_to_rgb_video(video_fgr)
                alpha_video = tensor_to_alpha_video(video_pha)
                record = write_standard_rgba_output(
                    output_dir=args.output_dir,
                    prompt_id=prompt_id,
                    model_name=args.model_name,
                    prompt_metadata=item["metadata"],
                    generation_metadata={
                        "base_seed": int(args.base_seed),
                        "sample_solver": args.sample_solver,
                        "sample_steps": int(args.sample_steps),
                        "sample_shift": float(args.sample_shift),
                        "sample_guide_scale": float(args.sample_guide_scale),
                        "alpha_shift_mean": float(args.alpha_shift_mean),
                        "frame_num_requested": int(args.frame_num),
                        "size": args.size,
                        "wan_repo": str(args.wan_repo),
                        "ckpt_dir": str(args.ckpt_dir),
                        "vae_lora_checkpoint": str(args.vae_lora_checkpoint),
                        "lora_path": str(args.lora_path),
                        "lightx2v_path": str(args.lightx2v_path),
                        "cache_path_mask": str(args.cache_path_mask),
                        "shard_index": int(args.shard_index),
                        "num_shards": int(args.num_shards),
                    },
                    rgb_video=rgb_video,
                    alpha_video=alpha_video,
                    fps=16,
                    export_to_video=export_to_video,
                    include_rgba_webm=include_rgba_webm,
                )
                logging.info("Saved prompt_id=%s assets: %s", prompt_id, record.assets)
        finally:
            release_memory(videos, video_fgr, video_pha)
            if dist.is_initialized():
                dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()
    logging.info("Finished.")


if __name__ == "__main__":
    random.seed()
    run(parse_args())
