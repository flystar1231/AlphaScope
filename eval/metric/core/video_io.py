"""RGBA frame and rendered-video IO helpers."""

from __future__ import annotations

from pathlib import Path

from metric.core.types import FrameBatch


def sample_indices(frame_count: int, sample_count: int) -> list[int]:
    if frame_count <= 0:
        return []
    if frame_count <= sample_count:
        return list(range(frame_count))
    if sample_count <= 1:
        return [0]
    return [
        round(i * (frame_count - 1) / (sample_count - 1)) for i in range(sample_count)
    ]


def read_rgba_frames(frames_dir: Path, indices: list[int] | None = None) -> FrameBatch:
    import numpy as np
    from PIL import Image

    paths = sorted(frames_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG RGBA frames found in {frames_dir}")
    selected = paths if indices is None else [paths[index] for index in indices]
    rgba = []
    for path in selected:
        frame = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0
        rgba.append(frame)
    array = np.stack(rgba, axis=0)
    return FrameBatch(rgb=array[..., :3], alpha=array[..., 3:4], paths=tuple(selected))


def read_video_frames(video_path: Path, indices: list[int] | None = None):
    import imageio.v3 as iio
    import numpy as np

    try:
        frames = iio.imread(video_path)
    except Exception as imageio_error:
        # Some evaluation environments have OpenCV video support but no
        # imageio FFmpeg/PyAV plugin. Use the already-required OpenCV runtime as
        # a deterministic local fallback before surfacing the decode error.
        import cv2

        capture = cv2.VideoCapture(str(video_path))
        decoded = []
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            decoded.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        capture.release()
        if not decoded:
            raise RuntimeError(
                f"Could not decode {video_path} with imageio or OpenCV"
            ) from imageio_error
        frames = np.stack(decoded, axis=0)
    if frames.ndim != 4:
        raise ValueError(
            f"Expected video frames [T,H,W,C], got {frames.shape} from {video_path}"
        )
    if frames.shape[-1] > 3:
        frames = frames[..., :3]
    if indices is not None:
        frames = frames[indices]
    return frames.astype(np.float32) / 255.0


def composite(rgb, alpha, background):
    import numpy as np

    bg = np.asarray(background, dtype=np.float32)
    if bg.ndim == 1:
        # Match either one frame [H,W,C] or a frame batch [T,H,W,C].  A
        # fixed four-dimensional background silently adds a leading axis to
        # single-frame composites, which then breaks PIL/model adapters.
        bg = bg.reshape((1,) * (np.ndim(rgb) - 1) + (bg.shape[0],))
    return np.clip(alpha * rgb + (1.0 - alpha) * bg, 0.0, 1.0)


def make_checkerboard(
    height: int, width: int, low: float = 0.2, high: float = 0.8, tile: int = 32
):
    import numpy as np

    yy, xx = np.indices((height, width))
    board = ((xx // tile + yy // tile) % 2).astype(np.float32)
    values = np.where(board > 0, high, low).astype(np.float32)
    return np.repeat(values[..., None], 3, axis=-1)


def srgb_to_linear(value):
    import numpy as np

    value = np.asarray(value, dtype=np.float32)
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(value):
    import numpy as np

    value = np.asarray(value, dtype=np.float32)
    return np.where(
        value <= 0.0031308, value * 12.92, 1.055 * np.power(value, 1.0 / 2.4) - 0.055
    )


def render_aware_composite(rgb, alpha, background):
    import numpy as np

    bg = np.asarray(background, dtype=np.float32)
    if bg.ndim == 1:
        bg = bg.reshape((1,) * (np.ndim(rgb) - 1) + (bg.shape[0],))
    rgb_linear = srgb_to_linear(rgb)
    bg_linear = srgb_to_linear(bg)
    rendered = linear_to_srgb(alpha * rgb_linear + (1.0 - alpha) * bg_linear)
    rendered = np.where(alpha <= 0.0, bg, np.where(alpha >= 1.0, rgb, rendered))
    quantized = np.floor(np.clip(rendered, 0.0, 1.0) * 255.0 + 0.5) / 255.0
    return quantized.astype(np.float32)
