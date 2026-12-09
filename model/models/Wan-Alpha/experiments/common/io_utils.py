import csv
import json
import logging
import os
import zipfile

import cv2
import imageio
import numpy as np
import torch


DEFAULT_PROMPT_COLUMNS = (
    "wan_alpha_prompt_cleaned",
    "prompt",
    "cleaned_prompt",
    "original_prompt",
)
DATASET_PREFIXES_TO_STRIP = (
    "rgba_week1_prompts_",
    "rgba_",
)


def init_logging(rank):
    """Keep rank-0 logs verbose and silence the other workers."""
    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
        )
    else:
        logging.basicConfig(level=logging.ERROR)


def sanitize_folder_name(value):
    folder_name = str(value).strip()
    if not folder_name:
        raise ValueError("Empty id is not allowed.")

    for separator in (os.sep, os.path.altsep):
        if separator:
            folder_name = folder_name.replace(separator, "_")
    return folder_name


def resolve_prompt_column(fieldnames, requested_column):
    if requested_column:
        if requested_column not in fieldnames:
            raise ValueError(
                f"Prompt column '{requested_column}' not found in CSV. "
                f"Available columns: {', '.join(fieldnames)}"
            )
        return requested_column

    for column in DEFAULT_PROMPT_COLUMNS:
        if column in fieldnames:
            return column

    raise ValueError(
        "Could not infer a prompt column from the CSV. "
        f"Tried: {', '.join(DEFAULT_PROMPT_COLUMNS)}. "
        f"Available columns: {', '.join(fieldnames)}"
    )


def load_csv_items(csv_path, id_column, prompt_column=None, row_limit=None, seed_column=None):
    with open(csv_path, newline="", encoding="utf-8-sig") as fin:
        reader = csv.DictReader(fin)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {csv_path}")
        if id_column not in reader.fieldnames:
            raise ValueError(
                f"ID column '{id_column}' not found in CSV. "
                f"Available columns: {', '.join(reader.fieldnames)}"
            )
        if seed_column and seed_column not in reader.fieldnames:
            raise ValueError(
                f"Seed column '{seed_column}' not found in CSV. "
                f"Available columns: {', '.join(reader.fieldnames)}"
            )

        resolved_prompt_column = resolve_prompt_column(reader.fieldnames, prompt_column)
        items = []
        seen_output_ids = {}

        for row_number, row in enumerate(reader, start=2):
            sample_id = (row.get(id_column) or "").strip()
            prompt = (row.get(resolved_prompt_column) or "").strip()

            if not sample_id:
                raise ValueError(f"Row {row_number} is missing '{id_column}'.")
            if not prompt:
                logging.warning("Skipping row %s because prompt is empty.", row_number)
                continue

            row_seed = None
            if seed_column:
                raw_seed = (row.get(seed_column) or "").strip()
                if not raw_seed:
                    raise ValueError(f"Row {row_number} is missing '{seed_column}'.")
                try:
                    row_seed = int(raw_seed)
                except ValueError as exc:
                    raise ValueError(
                        f"Row {row_number} has invalid seed '{raw_seed}' in '{seed_column}'."
                    ) from exc
                if row_seed < 0:
                    raise ValueError(f"Row {row_number} has negative seed '{row_seed}'.")

            output_id = sanitize_folder_name(sample_id)
            previous_row = seen_output_ids.get(output_id)
            if previous_row is not None:
                raise ValueError(
                    f"Duplicate output id '{output_id}' after sanitization. "
                    f"Found in rows {previous_row} and {row_number}."
                )

            seen_output_ids[output_id] = row_number
            items.append(
                {
                    "row_number": row_number,
                    "sample_id": sample_id,
                    "output_id": output_id,
                    "prompt": prompt,
                    "seed": row_seed,
                }
            )

            if row_limit is not None and len(items) >= row_limit:
                break

    if not items:
        raise ValueError(f"No valid prompt rows found in CSV: {csv_path}")

    return resolved_prompt_column, items


def infer_dataset_tag(csv_path):
    dataset_name = os.path.splitext(os.path.basename(csv_path))[0]
    dataset_name = sanitize_folder_name(dataset_name)

    normalized = dataset_name.lower()
    for prefix in DATASET_PREFIXES_TO_STRIP:
        if normalized.startswith(prefix):
            stripped = dataset_name[len(prefix) :]
            if stripped:
                return sanitize_folder_name(stripped)
    return dataset_name


def dataset_output_dir(output_root, dataset_tag):
    return os.path.join(output_root, sanitize_folder_name(dataset_tag))


def seed_output_dir(output_root, dataset_tag, method_tag, base_seed):
    return os.path.join(
        dataset_output_dir(output_root, dataset_tag),
        f"{method_tag}-seed_{base_seed}",
    )


def sample_output_dir(output_root, dataset_tag, method_tag, base_seed, output_id):
    return os.path.join(seed_output_dir(output_root, dataset_tag, method_tag, base_seed), output_id)


def pass1_output_dir(final_output_dir):
    return os.path.join(final_output_dir, "pass1")


def alpha_preview_path(output_dir):
    return os.path.join(output_dir, "alpha.mp4")


def alpha_tensor_path(output_dir):
    return os.path.join(output_dir, "alpha.pt")


def prior_mask_path(final_output_dir):
    return os.path.join(final_output_dir, "prior_mask.pt")


def prior_mask_preview_path(final_output_dir):
    return os.path.join(final_output_dir, "prior_mask.mp4")


def manifest_path(final_output_dir):
    return os.path.join(final_output_dir, "manifest.json")


def should_skip_final_output(final_output_dir):
    checkerboard_path = os.path.join(final_output_dir, "checkerboard.mp4")
    png_zip_path = os.path.join(final_output_dir, "pngs.zip")
    return (
        os.path.isfile(checkerboard_path)
        and os.path.isfile(png_zip_path)
        and os.path.isfile(alpha_preview_path(final_output_dir))
    )


def should_skip_two_pass_output(final_output_dir):
    pass1_dir = pass1_output_dir(final_output_dir)
    required_paths = (
        os.path.join(final_output_dir, "checkerboard.mp4"),
        os.path.join(final_output_dir, "pngs.zip"),
        alpha_preview_path(final_output_dir),
        prior_mask_path(final_output_dir),
        prior_mask_preview_path(final_output_dir),
        manifest_path(final_output_dir),
        os.path.join(pass1_dir, "checkerboard.mp4"),
        os.path.join(pass1_dir, "pngs.zip"),
        alpha_preview_path(pass1_dir),
        alpha_tensor_path(pass1_dir),
    )
    return all(os.path.isfile(path) for path in required_paths)


def create_checkerboard(size=8, pattern_size=(512, 512)):
    width, height = pattern_size
    yy, xx = np.indices((height, width))
    pattern = ((xx // size) + (yy // size)) % 2
    low = np.full((height, width, 1), 200, dtype=np.uint8)
    high = np.full((height, width, 1), 255, dtype=np.uint8)
    return np.where(pattern[..., None] == 0, low, high).repeat(3, axis=2)


def render_video(tensor_fgr, tensor_pha, value_range=(-1, 1)):
    """
    Convert Wan-Alpha outputs into:
    1. checkerboard preview frames
    2. BGRA frames for `pngs.zip`

    The current runners only save a single sample at a time, so this helper
    intentionally expects a batch size of 1 to stay simple and testable.
    """
    if tensor_fgr.ndim != 5 or tensor_pha.ndim != 5:
        raise ValueError("Expected tensors shaped as (B, C, T, H, W).")
    if tensor_fgr.shape[0] != 1 or tensor_pha.shape[0] != 1:
        raise ValueError("render_video only supports batch size 1.")

    min_value, max_value = value_range
    scale = max_value - min_value
    if scale <= 0:
        raise ValueError("value_range must have max > min.")

    tensor_fgr = tensor_fgr[0].detach().cpu().to(torch.float32).clamp(min_value, max_value)
    tensor_pha = tensor_pha[0].detach().cpu().to(torch.float32).clamp(min_value, max_value)

    tensor_fgr = ((tensor_fgr - min_value) / scale * 255.0).round().to(torch.uint8)
    tensor_pha = ((tensor_pha - min_value) / scale * 255.0).round().to(torch.uint8)

    frames_fgr = tensor_fgr.permute(1, 2, 3, 0).numpy()
    frames_pha = tensor_pha.permute(1, 2, 3, 0).numpy()

    frames = []
    for frame_fgr, frame_pha in zip(frames_fgr, frames_pha):
        alpha = frame_pha.mean(axis=2, keepdims=True).astype(np.uint8)
        # Keep the existing repo convention: the PNG zip stores color channels
        # in BGR order plus the alpha channel as the fourth channel.
        frame_bgra = np.concatenate([frame_fgr[:, :, ::-1], alpha], axis=2)
        frames.append(frame_bgra)

    checkerboard = create_checkerboard()
    video_checkerboard = []
    for frame_bgra in frames:
        alpha = frame_bgra[:, :, 3:].astype(np.float32) / 255.0
        board = cv2.resize(checkerboard, (frame_bgra.shape[1], frame_bgra.shape[0]))
        blended = frame_bgra[:, :, :3] * alpha + board * (1.0 - alpha)
        video_checkerboard.append(blended.astype(np.uint8)[:, :, ::-1])

    return video_checkerboard, frames


def save_preview_video(save_path, frames, fps=16):
    # Retry without an explicit codec so unit tests still work on leaner setups.
    for writer_kwargs in (
        {"fps": fps, "codec": "libx264", "quality": 8},
        {"fps": fps},
    ):
        writer = None
        try:
            writer = imageio.get_writer(save_path, **writer_kwargs)
            for frame in frames:
                writer.append_data(frame)
            writer.close()
            return
        except Exception:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            if os.path.exists(save_path):
                os.remove(save_path)

    if not frames:
        raise RuntimeError(f"Cannot save an empty preview video: {save_path}")

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        save_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV VideoWriter failed to open.")
        for frame in frames:
            writer.write(frame[:, :, ::-1])
    finally:
        writer.release()

    if not os.path.isfile(save_path) or os.path.getsize(save_path) == 0:
        raise RuntimeError(f"Failed to save preview video: {save_path}")


def save_png_zip(save_path, frames):
    with zipfile.ZipFile(save_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for index, image in enumerate(frames):
            success, buffer = cv2.imencode(".png", image)
            if not success:
                raise RuntimeError(f"Failed to encode image {index} into PNG.")
            zipf.writestr(f"img_{index:03d}.png", buffer.tobytes())


def alpha_frames_to_preview_frames(alpha_frames):
    if not isinstance(alpha_frames, torch.Tensor):
        alpha_frames = torch.as_tensor(alpha_frames)
    if alpha_frames.ndim != 3:
        raise ValueError("Expected alpha_frames shaped as (T, H, W).")

    alpha_uint8 = (
        alpha_frames.detach().cpu().to(torch.float32).clamp(0.0, 1.0) * 255.0
    ).round().to(torch.uint8).numpy()
    return [np.repeat(frame[:, :, None], 3, axis=2) for frame in alpha_uint8]


def save_alpha_preview_video(save_path, alpha_frames, fps=16):
    directory = os.path.dirname(save_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    save_preview_video(save_path, alpha_frames_to_preview_frames(alpha_frames), fps=fps)


def save_alpha_tensor(save_path, alpha_frames):
    directory = os.path.dirname(save_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    alpha_frames = torch.as_tensor(alpha_frames, dtype=torch.float32)
    if alpha_frames.ndim != 3:
        raise ValueError("Expected alpha_frames shaped as (T, H, W).")
    torch.save(alpha_frames.detach().cpu().clamp(0.0, 1.0), save_path)


def load_alpha_tensor(load_path):
    alpha_frames = torch.load(load_path, weights_only=False, map_location="cpu").to(torch.float32)
    if alpha_frames.ndim != 3:
        raise ValueError(f"Expected alpha tensor shaped as (T, H, W): {load_path}")
    return alpha_frames.clamp(0.0, 1.0)


def save_generation_outputs(output_dir, video_fgr, video_pha, fps=16, save_raw_alpha=False):
    os.makedirs(output_dir, exist_ok=True)
    preview_frames, rgba_frames = render_video(video_fgr[None], video_pha[None])
    alpha_frames = extract_alpha_frames_from_video_pha(video_pha)
    save_preview_video(os.path.join(output_dir, "checkerboard.mp4"), preview_frames, fps=fps)
    save_png_zip(os.path.join(output_dir, "pngs.zip"), rgba_frames)
    save_alpha_preview_video(alpha_preview_path(output_dir), alpha_frames, fps=fps)
    if save_raw_alpha:
        save_alpha_tensor(alpha_tensor_path(output_dir), alpha_frames)


def extract_alpha_frames_from_video_pha(video_pha, value_range=(-1, 1)):
    """Convert raw model alpha output `(C, T, H, W)` into `[0, 1]` alpha frames."""
    if not isinstance(video_pha, torch.Tensor):
        video_pha = torch.as_tensor(video_pha)
    if video_pha.ndim != 4:
        raise ValueError("Expected video_pha shaped as (C, T, H, W).")

    min_value, max_value = value_range
    scale = max_value - min_value
    if scale <= 0:
        raise ValueError("value_range must have max > min.")

    video_pha = video_pha.detach().cpu().to(torch.float32).clamp(min_value, max_value)
    alpha_frames = (video_pha.mean(dim=0) - min_value) / scale
    return alpha_frames.clamp(0.0, 1.0)


def load_alpha_frames_from_png_zip(zip_path):
    """
    Recover alpha from `pngs.zip`.

    We read the fourth channel directly instead of relying on preview videos,
    because the preview MP4 has already blended alpha onto a checkerboard.
    """
    alpha_frames = []
    with zipfile.ZipFile(zip_path, "r") as zipf:
        png_names = sorted(name for name in zipf.namelist() if name.lower().endswith(".png"))
        if not png_names:
            raise ValueError(f"No PNG files found in zip: {zip_path}")

        for png_name in png_names:
            encoded = np.frombuffer(zipf.read(png_name), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] < 4:
                raise ValueError(f"PNG '{png_name}' in {zip_path} does not contain alpha.")
            alpha_frames.append(torch.from_numpy(image[:, :, 3].astype(np.float32) / 255.0))

    return torch.stack(alpha_frames, dim=0)


def save_prior_mask(save_path, prior_mask):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(prior_mask.detach().cpu().to(torch.float32), save_path)


def load_prior_mask(load_path):
    return torch.load(load_path, weights_only=False, map_location="cpu").to(torch.float32)


def write_manifest(save_path, payload):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as fout:
        json.dump(payload, fout, ensure_ascii=False, indent=2, sort_keys=True)
