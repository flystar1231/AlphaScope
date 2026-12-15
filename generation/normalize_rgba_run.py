#!/usr/bin/env python3
"""Normalize an AlphaScope RGBA output run to a fixed video spec."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


METRIC_SOURCE = "rgba_frames contain unpremultiplied RGB foreground plus alpha as 4-channel PNG frames."
ASSET_KEYS = (
    "alpha",
    "foreground_rgb",
    "metadata",
    "premultiplied_rgb",
    "rendered_black",
    "rendered_checkerboard",
    "rendered_gray",
    "rendered_white",
    "rgba_frames",
    "rgba_webm",
)


def output_paths(output_dir: Path, prompt_id: str) -> dict[str, Path]:
    return {
        "rgba_frames": output_dir / "rgba_frames" / prompt_id,
        "rgba_webm": output_dir / "rgba_webm" / f"{prompt_id}.webm",
        "foreground_rgb": output_dir / "foreground_rgb" / f"{prompt_id}.mp4",
        "premultiplied_rgb": output_dir / "premultiplied_rgb" / f"{prompt_id}.mp4",
        "alpha": output_dir / "alpha" / f"{prompt_id}.mp4",
        "rendered_white": output_dir / "rendered_white" / f"{prompt_id}.mp4",
        "rendered_gray": output_dir / "rendered_gray" / f"{prompt_id}.mp4",
        "rendered_black": output_dir / "rendered_black" / f"{prompt_id}.mp4",
        "rendered_checkerboard": output_dir / "rendered_checkerboard" / f"{prompt_id}.mp4",
        "metadata": output_dir / "metadata" / f"{prompt_id}.json",
    }


def load_metadata(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)


def frame_indices(source_frame_count: int, source_fps: float, target_frame_count: int, target_fps: float) -> list[int]:
    indices: list[int] = []
    for target_index in range(target_frame_count):
        source_index = int(round(target_index * source_fps / target_fps))
        indices.append(min(source_index, source_frame_count - 1))
    return indices


def read_rgba(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0
    return rgba[..., :3], rgba[..., 3:4]


def resize_float_image(array: np.ndarray, width: int, height: int) -> np.ndarray:
    if array.shape[0] == height and array.shape[1] == width:
        return array
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    values = np.clip(array, 0.0, 1.0)
    if values.shape[-1] == 1:
        image = Image.fromarray((values[..., 0] * 255.0 + 0.5).astype(np.uint8), mode="L")
        resized = image.resize((width, height), resampling)
        return (np.asarray(resized, dtype=np.float32) / 255.0)[..., None]
    image = Image.fromarray((values * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    resized = image.resize((width, height), resampling)
    return np.asarray(resized, dtype=np.float32) / 255.0


def resize_alpha_aware(rgb: np.ndarray, alpha: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if rgb.shape[0] == height and rgb.shape[1] == width:
        return rgb, alpha
    premultiplied = rgb * alpha
    premultiplied_resized = resize_float_image(premultiplied, width, height)
    alpha_resized = resize_float_image(alpha, width, height)
    rgb_direct = resize_float_image(rgb, width, height)
    rgb_resized = np.where(alpha_resized > 1.0 / 255.0, premultiplied_resized / np.maximum(alpha_resized, 1e-6), rgb_direct)
    return np.clip(rgb_resized, 0.0, 1.0), np.clip(alpha_resized, 0.0, 1.0)


def load_normalized_frames(
    source_frames_dir: Path,
    indices: list[int],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    paths = sorted(source_frames_dir.glob("*.png"))
    rgb_frames = []
    alpha_frames = []
    for index in indices:
        rgb, alpha = read_rgba(paths[index])
        rgb, alpha = resize_alpha_aware(rgb, alpha, width, height)
        rgb_frames.append(rgb)
        alpha_frames.append(alpha)
    return np.stack(rgb_frames, axis=0), np.stack(alpha_frames, axis=0)


def write_rgba_frames(frames_dir: Path, rgb: np.ndarray, alpha: np.ndarray) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    rgba = np.concatenate([rgb, alpha], axis=-1)
    rgba_u8 = (np.clip(rgba, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    for index, frame in enumerate(rgba_u8):
        Image.fromarray(frame, mode="RGBA").save(frames_dir / f"{index:06d}.png")


def make_checkerboard(height: int, width: int, low: float = 0.2, high: float = 0.8, tile: int = 32) -> np.ndarray:
    yy, xx = np.indices((height, width))
    board = ((xx // tile + yy // tile) % 2).astype(np.float32)
    values = np.where(board > 0, high, low).astype(np.float32)
    return np.repeat(values[..., None], 3, axis=-1)


def srgb_to_linear(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    return np.where(value <= 0.0031308, value * 12.92, 1.055 * np.power(value, 1.0 / 2.4) - 0.055)


def render_aware_composite(
    rgb: np.ndarray,
    alpha: np.ndarray,
    background: tuple[float, float, float] | np.ndarray,
) -> np.ndarray:
    """Blend sRGB code values directly to match the paper's VBench previews."""
    bg = np.asarray(background, dtype=np.float32)
    if bg.ndim == 1:
        bg = bg.reshape(1, 1, 1, 3)
    return np.clip(alpha * rgb + (1.0 - alpha) * bg, 0.0, 1.0)


def write_png_sequence(frames: np.ndarray, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    frames_u8 = (np.clip(frames, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    for index, frame in enumerate(frames_u8):
        Image.fromarray(frame, mode="RGB").save(directory / f"{index:06d}.png")


def run_ffmpeg(command: list[str]) -> None:
    subprocess.run(command, check=True)


def write_rgb_mp4(path: Path, frames: np.ndarray, fps: int, ffmpeg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    with tempfile.TemporaryDirectory(prefix="alphascope_mp4_") as tmp:
        tmp_dir = Path(tmp)
        write_png_sequence(frames, tmp_dir)
        run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_dir / "%06d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(tmp_path),
            ]
        )
    os.replace(tmp_path, path)


def write_rgba_webm(path: Path, frames_dir: Path, fps: int, ffmpeg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    run_ffmpeg(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "%06d.png"),
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-auto-alt-ref",
            "0",
            "-crf",
            "20",
            "-b:v",
            "0",
            str(tmp_path),
        ]
    )
    os.replace(tmp_path, path)


def normalized_generation(
    generation: dict[str, Any],
    *,
    source_frame_count: int,
    source_fps: float,
    source_width: int,
    source_height: int,
    indices: list[int],
    source_dir: Path,
    target_frame_count: int,
    target_fps: int,
    target_width: int,
    target_height: int,
) -> dict[str, Any]:
    updated = dict(generation)
    updated["actual_frame_count"] = target_frame_count
    updated["fps"] = target_fps
    updated["height"] = target_height
    updated["width"] = target_width
    if "num_frames" in updated:
        updated["num_frames"] = target_frame_count
    if "frame_num" in updated:
        updated["frame_num"] = target_frame_count
    if "size" in updated:
        updated["size"] = f"{target_width}*{target_height}"
    updated["duration_seconds"] = target_frame_count / target_fps
    updated["normalization"] = {
        "source_run_dir": str(source_dir),
        "source_frame_count": int(source_frame_count),
        "source_fps": source_fps,
        "source_width": int(source_width),
        "source_height": int(source_height),
        "target_frame_count": int(target_frame_count),
        "target_fps": int(target_fps),
        "target_width": int(target_width),
        "target_height": int(target_height),
        "frame_indices": indices,
        "resize_mode": "alpha_aware_lanczos_resize_to_target",
        "rgb_transfer": "sRGB",
        "alpha_association": "straight_unassociated",
        "compositing_operator": "source_over",
        "compositing_space": "numeric_sRGB",
        "rendered_preview_version": "numeric_source_over",
    }
    return updated


def process_prompt(
    source_dir: str,
    output_dir: str,
    prompt_id: str,
    target_frame_count: int,
    target_fps: int,
    target_width: int,
    target_height: int,
    ffmpeg: str,
) -> str:
    source_root = Path(source_dir)
    output_root = Path(output_dir)
    source_metadata_path = source_root / "metadata" / f"{prompt_id}.json"
    source_frames_dir = source_root / "rgba_frames" / prompt_id
    metadata = load_metadata(source_metadata_path)
    generation = dict(metadata.get("generation") or {})
    paths = sorted(source_frames_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No RGBA frames found for {prompt_id}: {source_frames_dir}")

    source_frame_count = int(generation.get("actual_frame_count") or generation.get("num_frames") or generation.get("frame_num") or len(paths))
    source_fps = float(generation.get("fps") or target_fps)
    source_width = generation.get("width")
    source_height = generation.get("height")
    if not source_width or not source_height:
        with Image.open(paths[0]) as first_frame:
            source_width = source_width or first_frame.width
            source_height = source_height or first_frame.height
    indices = frame_indices(source_frame_count, source_fps, target_frame_count, target_fps)

    rgb, alpha = load_normalized_frames(source_frames_dir, indices, target_width, target_height)
    alpha_rgb = np.repeat(alpha, 3, axis=-1)
    out_paths = output_paths(output_root, prompt_id)

    write_rgba_frames(out_paths["rgba_frames"], rgb, alpha)
    write_rgba_webm(out_paths["rgba_webm"], out_paths["rgba_frames"], target_fps, ffmpeg)
    write_rgb_mp4(out_paths["foreground_rgb"], rgb, target_fps, ffmpeg)
    write_rgb_mp4(out_paths["premultiplied_rgb"], rgb * alpha_rgb, target_fps, ffmpeg)
    write_rgb_mp4(out_paths["alpha"], alpha_rgb, target_fps, ffmpeg)
    write_rgb_mp4(out_paths["rendered_white"], render_aware_composite(rgb, alpha, (1.0, 1.0, 1.0)), target_fps, ffmpeg)
    write_rgb_mp4(out_paths["rendered_gray"], render_aware_composite(rgb, alpha, (0.5, 0.5, 0.5)), target_fps, ffmpeg)
    write_rgb_mp4(out_paths["rendered_black"], render_aware_composite(rgb, alpha, (0.0, 0.0, 0.0)), target_fps, ffmpeg)
    write_rgb_mp4(
        out_paths["rendered_checkerboard"],
        render_aware_composite(rgb, alpha, make_checkerboard(target_height, target_width)),
        target_fps,
        ffmpeg,
    )

    updated_metadata = dict(metadata)
    updated_metadata["assets"] = {key: str(out_paths[key]) for key in ASSET_KEYS}
    updated_metadata["generation"] = normalized_generation(
        generation,
        source_frame_count=source_frame_count,
        source_fps=source_fps,
        source_width=source_width,
        source_height=source_height,
        indices=indices,
        source_dir=source_root,
        target_frame_count=target_frame_count,
        target_fps=target_fps,
        target_width=target_width,
        target_height=target_height,
    )
    updated_metadata["metric_source"] = METRIC_SOURCE
    write_json(out_paths["metadata"], updated_metadata)
    return prompt_id


def prompt_ids(source_dir: Path) -> list[str]:
    return sorted(path.stem for path in (source_dir / "metadata").glob("*.json"))


def ensure_output_root(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {output_dir}")
    for key in ASSET_KEYS:
        if key == "metadata":
            (output_dir / key).mkdir(parents=True, exist_ok=True)
        elif key == "rgba_frames":
            (output_dir / key).mkdir(parents=True, exist_ok=True)
        else:
            (output_dir / key).mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target-frames", type=int, default=16)
    parser.add_argument("--target-fps", type=int, default=8)
    parser.add_argument("--target-width", type=int, default=720)
    parser.add_argument("--target-height", type=int, default=480)
    parser.add_argument("--jobs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import imageio_ffmpeg

    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    ensure_output_root(output_dir)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    ids = prompt_ids(source_dir)
    if not ids:
        raise FileNotFoundError(f"No metadata JSON files found in {source_dir / 'metadata'}")

    worker_args = [
        (
            str(source_dir),
            str(output_dir),
            prompt_id,
            args.target_frames,
            args.target_fps,
            args.target_width,
            args.target_height,
            ffmpeg,
        )
        for prompt_id in ids
    ]

    done = 0
    if args.jobs <= 1:
        for item in worker_args:
            process_prompt(*item)
            done += 1
            if done % 10 == 0 or done == len(worker_args):
                print(f"{output_dir.name}: {done}/{len(worker_args)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(process_prompt, *item) for item in worker_args]
            for future in as_completed(futures):
                future.result()
                done += 1
                if done % 10 == 0 or done == len(worker_args):
                    print(f"{output_dir.name}: {done}/{len(worker_args)}", flush=True)

    print(f"Wrote normalized run: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
