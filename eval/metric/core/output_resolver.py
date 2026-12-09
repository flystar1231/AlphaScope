"""Canonical AlphaVBench output path resolver."""

from __future__ import annotations

from pathlib import Path


def canonical_assets(run_dir: Path, prompt_id: str) -> dict[str, Path]:
    return {
        "metadata": run_dir / "metadata" / f"{prompt_id}.json",
        "rgba_frames": run_dir / "rgba_frames" / prompt_id,
        "rgba_webm": run_dir / "rgba_webm" / f"{prompt_id}.webm",
        "foreground_rgb": run_dir / "foreground_rgb" / f"{prompt_id}.mp4",
        "premultiplied_rgb": run_dir / "premultiplied_rgb" / f"{prompt_id}.mp4",
        "alpha": run_dir / "alpha" / f"{prompt_id}.mp4",
        "rendered_white": run_dir / "rendered_white" / f"{prompt_id}.mp4",
        "rendered_gray": run_dir / "rendered_gray" / f"{prompt_id}.mp4",
        "rendered_black": run_dir / "rendered_black" / f"{prompt_id}.mp4",
        "rendered_checkerboard": run_dir / "rendered_checkerboard" / f"{prompt_id}.mp4",
    }


def assert_canonical_run_dir(run_dir: Path) -> None:
    required = ["metadata", "rgba_frames"]
    missing = [name for name in required if not (run_dir / name).exists()]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(
            f"{run_dir} is not a canonical AlphaVBench run directory. Missing: {joined}. "
            "Pass the directory that directly contains metadata/ and rgba_frames/."
        )
