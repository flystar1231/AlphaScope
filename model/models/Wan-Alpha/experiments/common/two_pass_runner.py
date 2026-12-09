import argparse
import gc
import logging
import os
import random
import sys

import torch
import torch.distributed as dist

from .io_utils import (
    alpha_preview_path,
    alpha_tensor_path,
    infer_dataset_tag,
    extract_alpha_frames_from_video_pha,
    init_logging,
    load_alpha_frames_from_png_zip,
    load_alpha_tensor,
    load_csv_items,
    load_prior_mask,
    manifest_path,
    pass1_output_dir,
    prior_mask_path,
    prior_mask_preview_path,
    sample_output_dir,
    save_alpha_preview_video,
    save_alpha_tensor,
    save_generation_outputs,
    save_prior_mask,
    seed_output_dir,
    should_skip_two_pass_output,
    write_manifest,
)


DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("yes", "true", "t", "y", "1"):
        return True
    if lowered in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected (True/False)")


def parse_size_string(size_string):
    normalized = size_string.lower().replace("x", "*")
    try:
        width_str, height_str = normalized.split("*", maxsplit=1)
        width = int(width_str)
        height = int(height_str)
    except Exception as exc:
        raise ValueError(f"Invalid size string: {size_string}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid size string: {size_string}")
    return width, height


def build_parser(description, default_output_dir):
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("--csv_path", type=str, required=True, help="Path to the prompt CSV.")
    parser.add_argument("--id_column", type=str, default="id", help="CSV column name for sample ids.")
    parser.add_argument(
        "--prompt_column",
        type=str,
        default=None,
        help="CSV column name for prompts. If omitted, try the common prompt columns in order.",
    )
    parser.add_argument("--row_limit", type=int, default=None, help="Optional limit on prompt rows.")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip samples that already contain the full final/pass1 alpha-aware output bundle.",
    )
    parser.add_argument(
        "--reuse_pass1_from_disk",
        action="store_true",
        help="Reuse pass1/alpha.pt or pass1/pngs.zip to rebuild the prior when prior_mask.pt is missing.",
    )
    parser.add_argument(
        "--pass1_source_root",
        type=str,
        default=None,
        help=(
            "Optional root or dataset dir for an existing two-pass method whose "
            "pass1/alpha.pt should be reused instead of running pass1."
        ),
    )
    parser.add_argument(
        "--pass1_source_method",
        type=str,
        default="C0",
        help="Method tag under --pass1_source_root used to resolve <method>-seed_<seed>/<id>/pass1/alpha.pt.",
    )

    parser.add_argument("--size", type=str, default="832*480", help="Generated video size as width*height.")
    parser.add_argument(
        "--frame_num",
        type=int,
        default=None,
        help="Number of frames. The expected format is 4n+1, e.g. 81.",
    )
    parser.add_argument("--ckpt_dir", type=str, default=None, help="Path to the Wan checkpoint directory.")
    parser.add_argument(
        "--vae_lora_checkpoint",
        type=str,
        default=None,
        help="Path to the Wan-Alpha VAE decoder LoRA checkpoint.",
    )
    parser.add_argument(
        "--offload_model",
        type=str2bool,
        default=None,
        help="Whether to offload the model to CPU between forward passes.",
    )
    parser.add_argument("--ulysses_size", type=int, default=1, help="Ulysses parallel size.")
    parser.add_argument("--ring_size", type=int, default=1, help="Ring attention parallel size.")
    parser.add_argument("--t5_fsdp", action="store_true", default=False, help="Enable FSDP for T5.")
    parser.add_argument("--t5_cpu", action="store_true", default=False, help="Place T5 on CPU.")
    parser.add_argument("--dit_fsdp", action="store_true", default=False, help="Enable FSDP for DiT.")
    parser.add_argument("--src_video", type=str, default=None, help="Unused placeholder for interface parity.")
    parser.add_argument("--src_mask", type=str, default=None, help="Unused placeholder for interface parity.")
    parser.add_argument(
        "--src_ref_images",
        type=str,
        default=None,
        help="Unused placeholder for interface parity.",
    )
    parser.add_argument("--lora_path", type=str, default=None, help="Path to the Wan-Alpha LoRA checkpoint.")
    parser.add_argument("--lora_ratio", type=float, default=0.8, help="LoRA ratio.")
    parser.add_argument(
        "--n_prompt",
        type=str,
        default=DEFAULT_NEGATIVE_PROMPT,
        help="Negative prompt for generation.",
    )
    parser.add_argument("--base_seed", type=int, default=-1, help="Base seed shared by pass1 and pass2.")
    parser.add_argument(
        "--seed_column",
        type=str,
        default=None,
        help="Optional CSV column containing a per-row seed. Overrides --base_seed for each sample.",
    )
    parser.add_argument(
        "--sample_solver",
        type=str,
        default="unipc",
        choices=["unipc", "dpm++"],
        help="Sampling solver.",
    )
    parser.add_argument("--sample_steps", type=int, default=None, help="Sampling steps.")
    parser.add_argument("--sample_shift", type=float, default=None, help="Flow matching shift.")
    parser.add_argument("--sample_guide_scale", type=float, default=5.0, help="CFG scale.")
    parser.add_argument(
        "--alpha_shift_mean",
        type=float,
        default=0.03,
        help="Mean shift magnitude used by Wan-Alpha.",
    )
    parser.add_argument(
        "--pass1_alpha_shift_mean",
        type=float,
        default=None,
        help="Optional mean shift magnitude for pass1. Defaults to --alpha_shift_mean.",
    )
    parser.add_argument(
        "--pass2_alpha_shift_mean",
        type=float,
        default=None,
        help="Optional mean shift magnitude for pass2. Defaults to --alpha_shift_mean.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=default_output_dir,
        help="Root directory for outputs.",
    )
    parser.add_argument(
        "--dataset_tag",
        type=str,
        default=None,
        help="Optional dataset name used as an extra output directory level. Defaults to the CSV filename.",
    )
    parser.add_argument("--lora_prefix", type=str, default="", help="Optional prefix added to every prompt.")
    parser.add_argument("--lightx2v_path", type=str, default=None, help="Path to the LightX2V checkpoint.")
    parser.add_argument(
        "--cache_path_mask",
        type=str,
        default=None,
        help="Path to the baseline Gaussian mask used in pass1.",
    )

    parser.add_argument(
        "--binary_threshold",
        type=float,
        default=0.5,
        help="Threshold used by C0 when binarizing pass1 alpha.",
    )
    parser.add_argument(
        "--continuous_blur_kernel",
        type=int,
        default=5,
        help="Gaussian blur kernel size used by C1.",
    )
    parser.add_argument(
        "--continuous_blur_sigma",
        type=float,
        default=1.0,
        help="Gaussian blur sigma used by C1.",
    )
    parser.add_argument(
        "--prior_resize_mode",
        type=str,
        default="bilinear",
        choices=["nearest", "bilinear", "bicubic"],
        help="Spatial resize mode used when mapping pass1 alpha to latent prior resolution.",
    )
    parser.add_argument(
        "--support_threshold",
        type=float,
        default=0.05,
        help="Low alpha threshold reserved for Week 2 support-prior methods.",
    )
    parser.add_argument(
        "--boundary_kernel",
        type=int,
        default=5,
        help="Morphology kernel reserved for Week 2 boundary-prior methods.",
    )
    parser.add_argument(
        "--residual_weight",
        type=float,
        default=0.4,
        help="Boundary residual weight reserved for Week 2 S+B methods.",
    )
    parser.add_argument(
        "--support_weight",
        type=float,
        default=1.0,
        help="Support prior weight reserved for Week 2 S+B methods.",
    )
    parser.add_argument(
        "--prior_confidence",
        type=float,
        default=1.0,
        help="Scalar confidence gate reserved for Week 2 S+B+Q methods.",
    )
    parser.add_argument(
        "--week2_method",
        type=str,
        default=None,
        help="Optional Week 2 method selector used by experiments.week2.inference.generate_week2.",
    )
    parser.add_argument(
        "--week3_method",
        type=str,
        default=None,
        help="Optional Week 3 method selector used by experiments.week3.inference.generate_week3.",
    )
    parser.add_argument("--refit_alpha_threshold", type=float, default=0.1)
    parser.add_argument("--refit_orient_threshold", type=float, default=0.9)
    parser.add_argument("--refit_shape_threshold", type=float, default=0.2)
    parser.add_argument("--refit_coverage_target", type=float, default=0.98)
    parser.add_argument("--refit_max_enlarge_iters", type=int, default=10)
    parser.add_argument("--refit_enlarge_step", type=float, default=1.12)

    return parser


def parse_args(description, default_output_dir):
    args = build_parser(description, default_output_dir).parse_args()
    finalize_args(args)
    return args


def finalize_args(args):
    if args.sample_steps is None:
        args.sample_steps = 50
    if args.sample_shift is None:
        args.sample_shift = 5.0
    if args.frame_num is None:
        args.frame_num = 81
    if (args.frame_num - 1) % 4 != 0:
        raise ValueError(f"frame_num must be 4n+1, got {args.frame_num}")
    if args.pass1_alpha_shift_mean is None:
        args.pass1_alpha_shift_mean = args.alpha_shift_mean
    if args.pass2_alpha_shift_mean is None:
        args.pass2_alpha_shift_mean = args.alpha_shift_mean

    parse_size_string(args.size)

    if not 0.0 <= args.binary_threshold <= 1.0:
        raise ValueError("binary_threshold must be within [0, 1].")
    if args.continuous_blur_kernel < 0:
        raise ValueError("continuous_blur_kernel must be non-negative.")
    if args.continuous_blur_sigma < 0:
        raise ValueError("continuous_blur_sigma must be non-negative.")
    if not 0.0 <= args.support_threshold <= 1.0:
        raise ValueError("support_threshold must be within [0, 1].")
    if args.boundary_kernel < 0:
        raise ValueError("boundary_kernel must be non-negative.")
    if args.residual_weight < 0:
        raise ValueError("residual_weight must be non-negative.")
    if args.support_weight < 0:
        raise ValueError("support_weight must be non-negative.")
    if not 0.0 <= args.prior_confidence <= 1.0:
        raise ValueError("prior_confidence must be within [0, 1].")

    if args.dataset_tag is None:
        args.dataset_tag = infer_dataset_tag(args.csv_path)

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(0, sys.maxsize)


def validate_runtime_paths(args):
    if not os.path.isfile(args.csv_path):
        raise FileNotFoundError(f"CSV file not found: {args.csv_path}")
    if not os.path.isdir(args.ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {args.ckpt_dir}")

    for name, path in (
        ("vae_lora_checkpoint", args.vae_lora_checkpoint),
        ("lora_path", args.lora_path),
        ("lightx2v_path", args.lightx2v_path),
        ("cache_path_mask", args.cache_path_mask),
    ):
        if path is None:
            raise ValueError(f"Please specify --{name}.")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} not found: {path}")


def initialize_runtime(args):
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank

    init_logging(rank)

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
            raise AssertionError("t5_fsdp and dit_fsdp are not supported without torch.distributed.")
        if args.ulysses_size > 1 or args.ring_size > 1:
            raise AssertionError("Context parallelism is not supported without torch.distributed.")

    if args.ulysses_size > 1 or args.ring_size > 1:
        if args.ulysses_size * args.ring_size != world_size:
            raise AssertionError("ulysses_size * ring_size must equal WORLD_SIZE.")
        from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel

        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=args.ring_size,
            ulysses_degree=args.ulysses_size,
        )

    return rank, world_size, local_rank, device


def maybe_broadcast_base_seed(args, rank):
    if dist.is_initialized():
        payload = [args.base_seed] if rank == 0 else [None]
        dist.broadcast_object_list(payload, src=0)
        args.base_seed = payload[0]


def create_real_pipeline(args, device, rank):
    import wan
    from wan.configs import WAN_CONFIGS

    cfg = WAN_CONFIGS["t2v-14B"]
    if args.ulysses_size > 1 and cfg.num_heads % args.ulysses_size != 0:
        raise AssertionError(
            f"`cfg.num_heads={cfg.num_heads}` cannot be divided evenly by `{args.ulysses_size=}`."
        )

    logging.info("Generation job args: %s", args)
    logging.info("Generation model config: %s", cfg)
    logging.info("Creating Wan-Alpha pipeline.")

    return wan.WanT2V_dora_lightx2v(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        vae_lora_checkpoint=args.vae_lora_checkpoint,
        lora_path=args.lora_path,
        lightx2v_path=args.lightx2v_path,
        lora_ratio=args.lora_ratio,
        device_id=device,
        rank=rank,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
        t5_cpu=args.t5_cpu,
    )


def compute_target_prior_shape(size_string, frame_num, vae_stride):
    width, height = parse_size_string(size_string)
    target_time = (frame_num - 1) // vae_stride[0] + 1
    target_height = height // vae_stride[1]
    target_width = width // vae_stride[2]
    return target_time, target_height, target_width


def load_baseline_mask(args, pipeline, target_prior_shape, allow_missing=False):
    if args.cache_path_mask:
        cpu_mask = torch.load(args.cache_path_mask, weights_only=False, map_location="cpu")
        return torch.as_tensor(cpu_mask, dtype=torch.float32).to(pipeline.device, dtype=torch.bfloat16)
    if allow_missing:
        target_time, target_height, target_width = target_prior_shape
        return torch.zeros(
            (target_time, target_height, target_width),
            dtype=torch.float32,
            device=pipeline.device,
        )
    raise ValueError("Please specify --cache_path_mask.")


def broadcast_tensor_from_rank0(rank0_tensor, device):
    dtype = torch.float32
    if not dist.is_initialized():
        return rank0_tensor.to(device=device, dtype=dtype)

    shape_payload = [list(rank0_tensor.shape)] if dist.get_rank() == 0 else [None]
    dist.broadcast_object_list(shape_payload, src=0)
    shape = shape_payload[0]

    if dist.get_rank() == 0:
        device_tensor = rank0_tensor.to(device=device, dtype=dtype)
    else:
        device_tensor = torch.empty(shape, device=device, dtype=dtype)

    dist.broadcast(device_tensor, src=0)
    return device_tensor


def item_seed(args, item):
    return item["seed"] if item.get("seed") is not None else args.base_seed


def build_manifest(args, method_tag, item, final_output_dir, prior_source, prior_mask, sample_seed):
    pass1_dir = pass1_output_dir(final_output_dir)
    manifest = {
        "method": method_tag,
        "sample_id": item["sample_id"],
        "output_id": item["output_id"],
        "row_number": item["row_number"],
        "base_seed": sample_seed,
        "seed_column": args.seed_column,
        "prompt": item["prompt"],
        "csv_path": args.csv_path,
        "dataset_tag": args.dataset_tag,
        "prompt_column": args.prompt_column,
        "size": args.size,
        "frame_num": args.frame_num,
        "sample_solver": args.sample_solver,
        "sample_steps": args.sample_steps,
        "sample_shift": args.sample_shift,
        "sample_guide_scale": args.sample_guide_scale,
        "alpha_shift_mean": args.alpha_shift_mean,
        "pass1_alpha_shift_mean": args.pass1_alpha_shift_mean,
        "pass2_alpha_shift_mean": args.pass2_alpha_shift_mean,
        "skip_existing": args.skip_existing,
        "reuse_pass1_from_disk": args.reuse_pass1_from_disk,
        "prior_source": prior_source,
        "prior_shape": list(prior_mask.shape),
        "binary_threshold": args.binary_threshold,
        "continuous_blur_kernel": args.continuous_blur_kernel,
        "continuous_blur_sigma": args.continuous_blur_sigma,
        "prior_resize_mode": args.prior_resize_mode,
        "support_threshold": args.support_threshold,
        "boundary_kernel": args.boundary_kernel,
        "residual_weight": args.residual_weight,
        "support_weight": args.support_weight,
        "prior_confidence": args.prior_confidence,
        "final_output_dir": final_output_dir,
        "final_alpha_preview_path": alpha_preview_path(final_output_dir),
        "pass1_output_dir": pass1_dir,
        "pass1_alpha_path": alpha_tensor_path(pass1_dir),
        "pass1_alpha_preview_path": alpha_preview_path(pass1_dir),
        "prior_mask_path": prior_mask_path(final_output_dir),
        "prior_mask_preview_path": prior_mask_preview_path(final_output_dir),
    }
    if getattr(args, "pass1_source_root", None):
        manifest["pass1_source_root"] = args.pass1_source_root
        manifest["pass1_source_method"] = getattr(args, "pass1_source_method", None)
        manifest["pass1_source_path"] = getattr(args, "current_pass1_source_path", None)
    prior_metadata = getattr(args, "current_prior_metadata", None)
    if prior_metadata:
        manifest["prior_metadata"] = prior_metadata
    return manifest


def resolve_external_pass1_alpha_path(args, method_tag, sample_seed, output_id):
    source_root = getattr(args, "pass1_source_root", None)
    if not source_root:
        return None

    source_root = os.path.abspath(source_root)
    dataset_tag = sanitize_dataset_tag(args.dataset_tag)
    source_method = getattr(args, "pass1_source_method", None) or method_tag

    candidates = []
    if os.path.basename(source_root) == dataset_tag:
        candidates.append(
            os.path.join(source_root, f"{source_method}-seed_{sample_seed}", output_id, "pass1", "alpha.pt")
        )
    candidates.append(
        os.path.join(
            source_root,
            dataset_tag,
            f"{source_method}-seed_{sample_seed}",
            output_id,
            "pass1",
            "alpha.pt",
        )
    )

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"Missing external pass1 alpha for method={source_method}, seed={sample_seed}, "
        f"output_id={output_id}. Expected one of: {', '.join(candidates)}"
    )


def sanitize_dataset_tag(dataset_tag):
    # Importing this from io_utils would create a less clear public surface; keep
    # the same path hygiene as sample_output_dir for source path resolution.
    return str(dataset_tag).strip().replace(os.sep, "_")


def unpack_prior_builder_result(result):
    if isinstance(result, tuple) and len(result) == 2:
        prior_mask, metadata = result
        return prior_mask, metadata
    return result, None


def should_skip_existing_output(final_output_dir, external_pass1=False):
    if not external_pass1:
        return should_skip_two_pass_output(final_output_dir)
    required_paths = (
        os.path.join(final_output_dir, "checkerboard.mp4"),
        os.path.join(final_output_dir, "pngs.zip"),
        alpha_preview_path(final_output_dir),
        prior_mask_path(final_output_dir),
        prior_mask_preview_path(final_output_dir),
        manifest_path(final_output_dir),
        alpha_tensor_path(pass1_output_dir(final_output_dir)),
        alpha_preview_path(pass1_output_dir(final_output_dir)),
    )
    return all(os.path.isfile(path) for path in required_paths)


def release_step_memory(*tensors):
    """
    Explicitly drop step-local tensors between passes and samples.

    Baseline generation only keeps one decoded sample alive at a time, while
    the two-pass runners decode twice per sample. Without eager cleanup,
    pass1/pass2 tensors can stay referenced until the next sample starts and
    cause rank0 to OOM during the next VAE decode.
    """
    _ = tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (None,) * len(tensors)


def run_two_pass_experiment(args, method_tag, prior_builder, pipeline_factory=None):
    using_real_pipeline = pipeline_factory is None
    if using_real_pipeline:
        validate_runtime_paths(args)
    if getattr(args, "dataset_tag", None) is None:
        args.dataset_tag = infer_dataset_tag(args.csv_path)
    if getattr(args, "pass1_alpha_shift_mean", None) is None:
        args.pass1_alpha_shift_mean = args.alpha_shift_mean
    if getattr(args, "pass2_alpha_shift_mean", None) is None:
        args.pass2_alpha_shift_mean = args.alpha_shift_mean
    if not hasattr(args, "prior_resize_mode"):
        args.prior_resize_mode = "bilinear"
    if not hasattr(args, "support_threshold"):
        args.support_threshold = 0.05
    if not hasattr(args, "boundary_kernel"):
        args.boundary_kernel = 5
    if not hasattr(args, "residual_weight"):
        args.residual_weight = 0.4
    if not hasattr(args, "support_weight"):
        args.support_weight = 1.0
    if not hasattr(args, "prior_confidence"):
        args.prior_confidence = 1.0
    if not hasattr(args, "seed_column"):
        args.seed_column = None

    rank, _, _, device = initialize_runtime(args)
    maybe_broadcast_base_seed(args, rank)

    if pipeline_factory is None:
        pipeline_factory = create_real_pipeline
    pipeline = pipeline_factory(args, device, rank)

    prompt_column, items = load_csv_items(
        args.csv_path,
        args.id_column,
        args.prompt_column,
        args.row_limit,
        seed_column=args.seed_column,
    )
    args.prompt_column = prompt_column

    if rank == 0:
        logging.info(
            "Loaded %s prompts from %s using id column '%s' and prompt column '%s'.",
            len(items),
            args.csv_path,
            args.id_column,
            prompt_column,
        )

    target_prior_shape = compute_target_prior_shape(args.size, args.frame_num, pipeline.vae_stride)
    baseline_mask = load_baseline_mask(
        args,
        pipeline,
        target_prior_shape,
        allow_missing=not using_real_pipeline,
    )
    if rank == 0:
        args.current_baseline_mask_cpu = baseline_mask.detach().cpu().to(torch.float32)

    try:
        for index, item in enumerate(items, start=1):
            args.current_item = item
            sample_seed = item_seed(args, item)
            os.makedirs(seed_output_dir(args.output_dir, args.dataset_tag, method_tag, sample_seed), exist_ok=True)
            final_output_dir = sample_output_dir(
                args.output_dir,
                args.dataset_tag,
                method_tag,
                sample_seed,
                item["output_id"],
            )
            pass1_dir = pass1_output_dir(final_output_dir)
            pass1_alpha_path = alpha_tensor_path(pass1_dir)
            cached_prior_path = prior_mask_path(final_output_dir)
            cached_manifest_path = manifest_path(final_output_dir)
            external_pass1_alpha_path = None

            if args.skip_existing and should_skip_existing_output(
                final_output_dir,
                external_pass1=bool(getattr(args, "pass1_source_root", None)),
            ):
                if rank == 0:
                    logging.info(
                        "[%s/%s] Skipping %s because final outputs already exist in %s",
                        index,
                        len(items),
                        item["sample_id"],
                        final_output_dir,
                    )
                if dist.is_initialized():
                    dist.barrier()
                continue

            prompt = args.lora_prefix + item["prompt"]
            if rank == 0:
                logging.info(
                    "[%s/%s] Running %s for id=%s seed=%s",
                    index,
                    len(items),
                    method_tag,
                    item["sample_id"],
                    sample_seed,
                )
                logging.info("Input prompt: %s", prompt)

            prior_resolution = None
            if rank == 0:
                if os.path.isfile(cached_prior_path) and os.path.isfile(pass1_alpha_path):
                    prior_resolution = "cached_prior_pt"
                elif getattr(args, "pass1_source_root", None):
                    external_pass1_alpha_path = resolve_external_pass1_alpha_path(
                        args,
                        method_tag,
                        sample_seed,
                        item["output_id"],
                    )
                    prior_resolution = "external_pass1_alpha_pt"
                elif args.reuse_pass1_from_disk and os.path.isfile(pass1_alpha_path):
                    prior_resolution = "pass1_alpha_pt"
                elif args.reuse_pass1_from_disk and os.path.isfile(os.path.join(pass1_dir, "pngs.zip")):
                    prior_resolution = "pass1_png_zip"
                else:
                    prior_resolution = "run_pass1"

            if dist.is_initialized():
                payload = [prior_resolution, external_pass1_alpha_path]
                dist.broadcast_object_list(payload, src=0)
                prior_resolution, external_pass1_alpha_path = payload

            prior_mask_cpu = None
            prior_metadata = None
            alpha_frames = None
            pass1_outputs = None
            pass1_fgr = None
            pass1_pha = None
            pass2_outputs = None
            final_fgr = None
            final_pha = None
            prior_mask_device = None
            args.current_prior_metadata = None
            args.current_pass1_source_path = external_pass1_alpha_path
            try:
                if prior_resolution == "cached_prior_pt":
                    if rank == 0:
                        prior_mask_cpu = load_prior_mask(cached_prior_path)
                        alpha_frames = load_alpha_tensor(pass1_alpha_path)
                        save_alpha_preview_video(alpha_preview_path(pass1_dir), alpha_frames)
                        save_alpha_preview_video(prior_mask_preview_path(final_output_dir), prior_mask_cpu)
                elif prior_resolution == "external_pass1_alpha_pt":
                    if rank == 0:
                        alpha_frames = load_alpha_tensor(external_pass1_alpha_path)
                        save_alpha_tensor(pass1_alpha_path, alpha_frames)
                        save_alpha_preview_video(alpha_preview_path(pass1_dir), alpha_frames)
                        prior_mask_cpu, prior_metadata = unpack_prior_builder_result(
                            prior_builder(alpha_frames, *target_prior_shape, args)
                        )
                        args.current_prior_metadata = prior_metadata
                        save_prior_mask(cached_prior_path, prior_mask_cpu)
                        save_alpha_preview_video(prior_mask_preview_path(final_output_dir), prior_mask_cpu)
                elif prior_resolution == "pass1_alpha_pt":
                    if rank == 0:
                        alpha_frames = load_alpha_tensor(pass1_alpha_path)
                        save_alpha_preview_video(alpha_preview_path(pass1_dir), alpha_frames)
                        prior_mask_cpu, prior_metadata = unpack_prior_builder_result(
                            prior_builder(alpha_frames, *target_prior_shape, args)
                        )
                        args.current_prior_metadata = prior_metadata
                        save_prior_mask(cached_prior_path, prior_mask_cpu)
                        save_alpha_preview_video(prior_mask_preview_path(final_output_dir), prior_mask_cpu)
                elif prior_resolution == "pass1_png_zip":
                    if rank == 0:
                        alpha_frames = load_alpha_frames_from_png_zip(os.path.join(pass1_dir, "pngs.zip"))
                        save_alpha_tensor(pass1_alpha_path, alpha_frames)
                        save_alpha_preview_video(alpha_preview_path(pass1_dir), alpha_frames)
                        prior_mask_cpu, prior_metadata = unpack_prior_builder_result(
                            prior_builder(alpha_frames, *target_prior_shape, args)
                        )
                        args.current_prior_metadata = prior_metadata
                        save_prior_mask(cached_prior_path, prior_mask_cpu)
                        save_alpha_preview_video(prior_mask_preview_path(final_output_dir), prior_mask_cpu)
                elif prior_resolution == "run_pass1":
                    pass1_outputs = pipeline.generate_mask(
                        args.pass1_alpha_shift_mean,
                        baseline_mask,
                        prompt,
                        size=parse_size_string(args.size),
                        frame_num=args.frame_num,
                        shift=args.sample_shift,
                        sample_solver=args.sample_solver,
                        sampling_steps=args.sample_steps,
                        guide_scale=args.sample_guide_scale,
                        seed=sample_seed,
                        n_prompt=args.n_prompt,
                        offload_model=args.offload_model,
                    )
                    if rank == 0:
                        pass1_fgr, pass1_pha = pass1_outputs
                        save_generation_outputs(pass1_dir, pass1_fgr, pass1_pha, save_raw_alpha=True)
                        alpha_frames = extract_alpha_frames_from_video_pha(pass1_pha)
                        prior_mask_cpu, prior_metadata = unpack_prior_builder_result(
                            prior_builder(alpha_frames, *target_prior_shape, args)
                        )
                        args.current_prior_metadata = prior_metadata
                        save_prior_mask(cached_prior_path, prior_mask_cpu)
                        save_alpha_preview_video(prior_mask_preview_path(final_output_dir), prior_mask_cpu)

                    # Free pass1 decoded tensors before pass2 starts so the next
                    # VAE decode does not compete with stale outputs from pass1.
                    pass1_outputs, pass1_fgr, pass1_pha, alpha_frames = release_step_memory(
                        pass1_outputs,
                        pass1_fgr,
                        pass1_pha,
                        alpha_frames,
                    )
                else:
                    raise ValueError(f"Unknown prior resolution strategy: {prior_resolution}")

                if rank == 0 and prior_mask_cpu is None:
                    raise RuntimeError("Rank 0 failed to construct the pass2 prior.")

                # Build the prior once on rank 0 and broadcast it so every worker samples
                # the same pass2 video without re-reading zip files independently.
                prior_mask_device = broadcast_tensor_from_rank0(prior_mask_cpu, pipeline.device).to(
                    dtype=torch.bfloat16 if pipeline.device.type == "cuda" else torch.float32
                )

                pass2_outputs = pipeline.generate_mask(
                    args.pass2_alpha_shift_mean,
                    prior_mask_device,
                    prompt,
                    size=parse_size_string(args.size),
                    frame_num=args.frame_num,
                    shift=args.sample_shift,
                    sample_solver=args.sample_solver,
                    sampling_steps=args.sample_steps,
                    guide_scale=args.sample_guide_scale,
                    seed=sample_seed,
                    n_prompt=args.n_prompt,
                    offload_model=args.offload_model,
                )

                if rank == 0:
                    final_fgr, final_pha = pass2_outputs
                    save_generation_outputs(final_output_dir, final_fgr, final_pha)
                    write_manifest(
                        cached_manifest_path,
                        build_manifest(
                            args,
                            method_tag,
                            item,
                            final_output_dir,
                            prior_resolution,
                            prior_mask_cpu,
                            sample_seed,
                        ),
                    )
            finally:
                # Clear any decoded outputs and per-sample priors before the next
                # sample starts. This keeps C0/C1 closer to baseline memory usage.
                (
                    alpha_frames,
                    pass1_outputs,
                    pass1_fgr,
                    pass1_pha,
                    prior_mask_cpu,
                    prior_mask_device,
                    pass2_outputs,
                    final_fgr,
                    final_pha,
                ) = release_step_memory(
                    alpha_frames,
                    pass1_outputs,
                    pass1_fgr,
                    pass1_pha,
                    prior_mask_cpu,
                    prior_mask_device,
                    pass2_outputs,
                    final_fgr,
                    final_pha,
                )

            if dist.is_initialized():
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
