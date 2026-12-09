#!/usr/bin/env python3
"""Standard AlphaVBench RGBA output contract.

Model adapters should pass unpremultiplied RGB frames and a single alpha channel.
This module owns the on-disk layout, preview renders, metadata, and completion
checks so different generators can share the same benchmark outputs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


METRIC_SOURCE = "rgba_frames contain unpremultiplied RGB foreground plus alpha as 4-channel PNG frames."


@dataclass(frozen=True)
class AlphaVBenchOutputRecord:
    prompt_id: str
    paths: dict[str, Path]
    actual_frame_count: int
    height: int
    width: int
    rgba_webm_written: bool

    @property
    def assets(self) -> dict[str, str]:
        return {key: str(value) for key, value in self.paths.items()}

    def generated_event(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "rgba_frames": str(self.paths["rgba_frames"]),
            "rgba_webm": str(self.paths["rgba_webm"]) if self.rgba_webm_written else None,
            "foreground_rgb_path": str(self.paths["foreground_rgb"]),
            "premultiplied_rgb_path": str(self.paths["premultiplied_rgb"]),
            "alpha_path": str(self.paths["alpha"]),
            "rendered_white_path": str(self.paths["rendered_white"]),
            "rendered_gray_path": str(self.paths["rendered_gray"]),
            "rendered_black_path": str(self.paths["rendered_black"]),
            "rendered_checkerboard_path": str(self.paths["rendered_checkerboard"]),
            "metadata_path": str(self.paths["metadata"]),
            "actual_frame_count": self.actual_frame_count,
        }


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


def nonempty_file(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def rgba_frames_complete(frames_dir: Path, num_frames: int) -> bool:
    if not frames_dir.exists() or not frames_dir.is_dir():
        return False
    for index in range(num_frames):
        frame_path = frames_dir / f"{index:06d}.png"
        if not nonempty_file(frame_path):
            return False
    return True


def output_complete(output_dir: Path, prompt_id: str, num_frames: int, require_rgba_webm: bool) -> bool:
    paths = output_paths(output_dir, prompt_id)
    required_frame_count = num_frames
    if paths["metadata"].exists():
        try:
            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            required_frame_count = int(metadata.get("generation", {}).get("actual_frame_count", required_frame_count))
        except (json.JSONDecodeError, TypeError, ValueError):
            required_frame_count = num_frames

    required_files = [
        paths["foreground_rgb"],
        paths["premultiplied_rgb"],
        paths["alpha"],
        paths["rendered_white"],
        paths["rendered_gray"],
        paths["rendered_black"],
        paths["rendered_checkerboard"],
        paths["metadata"],
    ]
    if require_rgba_webm:
        required_files.append(paths["rgba_webm"])

    return rgba_frames_complete(paths["rgba_frames"], required_frame_count) and all(
        nonempty_file(path) for path in required_files
    )


def tmp_file(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")


def tmp_frames_dir(frames_dir: Path) -> Path:
    return frames_dir.with_name(f".{frames_dir.name}.{os.getpid()}.tmp")


def cleanup_tmp_outputs(paths: dict[str, Path]) -> None:
    for key, path in paths.items():
        candidate = tmp_frames_dir(path) if key == "rgba_frames" else tmp_file(path)
        if not candidate.exists():
            continue
        if candidate.is_dir():
            shutil.rmtree(candidate)
        else:
            candidate.unlink()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_file(path)
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)


def write_video_atomic(path: Path, frames: Any, fps: int, export_to_video: Callable[..., Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_file(path)
    export_to_video(frames, str(tmp_path), fps=fps)
    os.replace(tmp_path, path)


def normalize_rgba_videos(rgb_video: Any, alpha_video: Any):
    import numpy as np

    rgb = _as_float01(rgb_video, "rgb_video")
    alpha = _as_float01(alpha_video, "alpha_video")

    if rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError(f"rgb_video must have shape [T, H, W, 3], got {rgb.shape}")
    if alpha.ndim == 3:
        alpha = alpha[..., None]
    if alpha.ndim != 4 or alpha.shape[-1] != 1:
        raise ValueError(f"alpha_video must have shape [T, H, W] or [T, H, W, 1], got {alpha.shape}")
    if rgb.shape[:3] != alpha.shape[:3]:
        raise ValueError(f"rgb_video and alpha_video dimensions do not match: {rgb.shape} vs {alpha.shape}")

    return rgb, alpha


def _as_float01(array: Any, name: str):
    import numpy as np

    value = np.asarray(array)
    if np.issubdtype(value.dtype, np.integer):
        dtype_info = np.iinfo(value.dtype)
        value = value.astype(np.float32) / float(dtype_info.max)
    else:
        value = value.astype(np.float32, copy=False)
    if value.size == 0:
        raise ValueError(f"{name} must not be empty")
    return np.clip(value, 0.0, 1.0)


def write_rgba_frames(frames_dir: Path, frames_rgb: Any, alpha: Any) -> None:
    import numpy as np
    from PIL import Image

    frames_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = tmp_frames_dir(frames_dir)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    rgb_u8 = (np.clip(frames_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    alpha_u8 = (np.clip(alpha, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    rgba_u8 = np.concatenate([rgb_u8, alpha_u8], axis=-1)
    for index, frame in enumerate(rgba_u8):
        Image.fromarray(frame, mode="RGBA").save(tmp_dir / f"{index:06d}.png")

    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    os.replace(tmp_dir, frames_dir)


def write_rgba_webm(path: Path, frames_dir: Path, fps: int) -> None:
    import imageio_ffmpeg

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_file(path)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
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
    subprocess.check_call(command)
    os.replace(tmp_path, path)


def make_checkerboard(height: int, width: int, low: float = 0.2, high: float = 0.8, tile: int = 32):
    import numpy as np

    yy, xx = np.indices((height, width))
    board = ((xx // tile + yy // tile) % 2).astype(np.float32)
    values = np.where(board > 0, high, low).astype(np.float32)
    return np.repeat(values[..., None], 3, axis=-1)


def composite(frames_rgb: Any, alpha: Any, background: Any):
    import numpy as np

    bg = np.asarray(background, dtype=np.float32)
    return np.clip(alpha * frames_rgb + (1.0 - alpha) * bg, 0.0, 1.0)


def write_standard_rgba_output(
    *,
    output_dir: Path,
    prompt_id: str,
    model_name: str,
    prompt_metadata: dict[str, Any],
    generation_metadata: dict[str, Any],
    rgb_video: Any,
    alpha_video: Any,
    fps: int,
    export_to_video: Callable[..., Any],
    include_rgba_webm: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> AlphaVBenchOutputRecord:
    import numpy as np

    paths = output_paths(output_dir, prompt_id)
    rgb_video, alpha_video = normalize_rgba_videos(rgb_video, alpha_video)
    actual_frame_count, height, width = rgb_video.shape[:3]

    alpha_preview = np.repeat(alpha_video, 3, axis=-1)
    premultiplied_rgb = rgb_video * alpha_preview

    write_rgba_frames(paths["rgba_frames"], rgb_video, alpha_video)
    if include_rgba_webm:
        write_rgba_webm(paths["rgba_webm"], paths["rgba_frames"], fps)

    write_video_atomic(paths["foreground_rgb"], rgb_video, fps, export_to_video)
    write_video_atomic(paths["premultiplied_rgb"], premultiplied_rgb, fps, export_to_video)
    write_video_atomic(paths["alpha"], alpha_preview, fps, export_to_video)
    write_video_atomic(paths["rendered_white"], composite(rgb_video, alpha_video, (1.0, 1.0, 1.0)), fps, export_to_video)
    write_video_atomic(paths["rendered_gray"], composite(rgb_video, alpha_video, (0.5, 0.5, 0.5)), fps, export_to_video)
    write_video_atomic(paths["rendered_black"], composite(rgb_video, alpha_video, (0.0, 0.0, 0.0)), fps, export_to_video)
    write_video_atomic(paths["rendered_checkerboard"], composite(rgb_video, alpha_video, make_checkerboard(height, width)), fps, export_to_video)

    generation = dict(generation_metadata)
    generation["actual_frame_count"] = int(actual_frame_count)
    generation.setdefault("height", int(height))
    generation.setdefault("width", int(width))
    generation.setdefault("fps", int(fps))

    metadata = {
        "model": model_name,
        "prompt_metadata": prompt_metadata,
        "generation": generation,
        "assets": {key: str(value) for key, value in paths.items()},
        "metric_source": METRIC_SOURCE,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    write_json_atomic(paths["metadata"], metadata)

    return AlphaVBenchOutputRecord(
        prompt_id=prompt_id,
        paths=paths,
        actual_frame_count=int(actual_frame_count),
        height=int(height),
        width=int(width),
        rgba_webm_written=include_rgba_webm,
    )
