"""Input validation and invalid guards."""

from __future__ import annotations

from metric.core.types import BenchmarkSample, ValidationResult
from metric.core.video_io import read_rgba_frames


def validate_sample(
    sample: BenchmarkSample, thresholds: dict[str, float]
) -> ValidationResult:
    reasons: list[str] = []
    warnings: list[str] = []
    if sample.load_error:
        reasons.append(sample.load_error)

    frames_dir = sample.assets["rgba_frames"]
    if not frames_dir.exists() or not frames_dir.is_dir():
        reasons.append("missing_rgba_frames")
    else:
        frame_paths = sorted(frames_dir.glob("*.png"))
        expected = sample.generation_metadata.get("actual_frame_count")
        if not frame_paths:
            reasons.append("empty_rgba_frames")
        if expected is not None:
            try:
                expected_count = int(expected)
            except (TypeError, ValueError):
                reasons.append(f"invalid_actual_frame_count: {expected!r}")
            else:
                if len(frame_paths) != expected_count:
                    reasons.append(
                        f"frame_count_mismatch: expected {expected_count}, found {len(frame_paths)}"
                    )

    for key in ["metadata", "rendered_white"]:
        path = sample.assets[key]
        if not path.exists() and not (
            key == "metadata" and sample.load_error == "missing_metadata"
        ):
            reasons.append(f"missing_{key}")

    if reasons:
        return ValidationResult(
            valid=False, reasons=tuple(reasons), warnings=tuple(warnings)
        )

    try:
        batch = read_rgba_frames(frames_dir)
        alpha = batch.alpha
    except Exception as exc:
        return ValidationResult(
            valid=False, reasons=(f"rgba_read_error: {exc}",), warnings=tuple(warnings)
        )

    low = thresholds["alpha_support"]
    high = thresholds["soft_alpha_high"]
    if float(alpha.max()) <= low:
        reasons.append("alpha_all_empty")
    if float(alpha.min()) >= high:
        reasons.append("alpha_all_opaque")
    return ValidationResult(
        valid=not reasons, reasons=tuple(reasons), warnings=tuple(warnings)
    )
