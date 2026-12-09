"""Rendered RGB video quality metrics."""

from __future__ import annotations

from metric.core.types import BenchmarkSample, EvalConfig, MetricResult
from metric.core.video_io import (
    read_rgba_frames,
    render_aware_composite,
    sample_indices,
)
from metric.metrics.common import result_error
from metric.models.vlm_judge_prompts import render_naturalness_prompt, render_ta_prompt


HIGHER = "higher_is_better"
FIVE_POINT_MIN = 1.0
FIVE_POINT_MAX = 5.0


def normalize_five_point_score(value: float) -> float:
    """Map a valid 1--5 judge score onto the formal [0, 1] range."""

    raw = float(value)
    if not FIVE_POINT_MIN <= raw <= FIVE_POINT_MAX:
        raise ValueError(f"five-point score out of range: {raw}")
    return (raw - FIVE_POINT_MIN) / (FIVE_POINT_MAX - FIVE_POINT_MIN)


def _text_alignment_score(scores: dict) -> tuple[float, float, bool | None]:
    raw_value = float(scores["text_alignment"])
    major_requirement = scores.get("text_alignment_major_requirement_satisfied")
    if major_requirement is False:
        return min(raw_value, 2.0), raw_value, False
    return (
        raw_value,
        raw_value,
        major_requirement if isinstance(major_requirement, bool) else None,
    )


def _vlm_input(sample: BenchmarkSample, config: EvalConfig, context):
    import numpy as np

    inspection_view_id = str(
        config.vlm.get("inspection_view_id", "black_white_split")
    )
    key = f"vlm_input::{inspection_view_id}::{sample.prompt_id}"
    if key in context.runtime_cache:
        return context.runtime_cache[key]

    if inspection_view_id != "black_white_split":
        raise ValueError(f"unsupported VLM inspection view: {inspection_view_id}")

    frame_paths = sorted(sample.assets["rgba_frames"].glob("*.png"))
    indices = sample_indices(len(frame_paths), config.sample_frames)
    batch = read_rgba_frames(sample.assets["rgba_frames"], indices)
    height, width = batch.rgb.shape[1:3]
    background = np.zeros((height, width, 3), dtype=np.float32)
    background[:, width // 2 :] = 1.0
    frames = render_aware_composite(batch.rgb, batch.alpha, background)
    fps = float(sample.generation_metadata.get("fps", 0.0) or 0.0)
    temporal_metadata = {
        "total_num_frames": len(frame_paths),
        "fps": fps if fps > 0.0 else None,
        "frames_indices": indices,
        "inspection_view_id": inspection_view_id,
    }
    payload = (frames, indices, temporal_metadata)
    context.runtime_cache[key] = payload
    return payload


def _vlm_scores(
    sample: BenchmarkSample, config: EvalConfig, context, metric: str
) -> dict:
    key = f"vlm::{metric}::{sample.prompt_id}"
    if key in context.runtime_cache:
        return context.runtime_cache[key]

    frames, indices, temporal_metadata = _vlm_input(sample, config, context)
    if metric == "TA":
        prompt_id = str(config.vlm.get("ta_judge_prompt_id", "text_alignment_judge"))
        judge_prompt = render_ta_prompt(prompt_id, sample.prompt)
    elif metric == "Naturalness":
        prompt_id = str(
            config.vlm.get("naturalness_judge_prompt_id", "naturalness_plausibility_judge")
        )
        judge_prompt = render_naturalness_prompt(prompt_id)
    else:
        raise ValueError(f"unsupported VLM metric: {metric}")
    result = context.get_vlm().score(
        frames, judge_prompt, temporal_metadata=temporal_metadata
    )
    result["_sampled_indices"] = indices
    result["_judge_prompt_id"] = prompt_id
    context.runtime_cache[key] = result
    return result


def compute_ta(sample: BenchmarkSample, config: EvalConfig, context) -> MetricResult:
    name = "TA"
    try:
        scores = _vlm_scores(sample, config, context, "TA")
        capped_value, raw_value, major_requirement = _text_alignment_score(scores)
        value = normalize_five_point_score(capped_value)
        return MetricResult(
            name=name,
            value=value,
            direction=HIGHER,
            details={
                "reason": scores.get("text_alignment_reason"),
                "raw_judge_value": raw_value,
                "capped_judge_value": capped_value,
                "normalization": "(capped_judge_value - 1) / 4",
                "formal_value_range": [0.0, 1.0],
                "major_requirement_satisfied": major_requirement,
                "major_requirement_cap_applied": bool(
                    major_requirement is False and raw_value > capped_value
                ),
                "sampled_indices": scores.get("_sampled_indices", []),
                "judge_prompt_id": scores.get("_judge_prompt_id"),
                "prompt_visible_to_judge": True,
                "inspection_view_id": config.vlm.get("inspection_view_id"),
            },
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)


def compute_naturalness(
    sample: BenchmarkSample, config: EvalConfig, context
) -> MetricResult:
    name = "Naturalness"
    try:
        scores = _vlm_scores(sample, config, context, "Naturalness")
        raw_value = float(scores["naturalness"])
        value = normalize_five_point_score(raw_value)
        return MetricResult(
            name=name,
            value=value,
            direction=HIGHER,
            details={
                "reason": scores.get("naturalness_reason"),
                "raw_judge_value": raw_value,
                "normalization": "(raw_judge_value - 1) / 4",
                "formal_value_range": [0.0, 1.0],
                "sampled_indices": scores.get("_sampled_indices", []),
                "judge_prompt_id": scores.get("_judge_prompt_id"),
                "prompt_visible_to_judge": False,
                "inspection_view_id": config.vlm.get("inspection_view_id"),
            },
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)


def _vbench_metric(
    sample: BenchmarkSample, config: EvalConfig, context, name: str
) -> MetricResult:
    try:
        from pathlib import Path

        eval_dir = context.runtime_cache.get("eval_dir")
        output_path = Path(eval_dir) / "cache" / "vbench" if eval_dir else None
        value = context.get_vbench().score(
            name, sample.assets["rendered_white"], output_path=output_path
        )
        return MetricResult(
            name=name,
            value=float(value),
            direction=HIGHER,
            details={"source": "vbench"},
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)


def compute_aesthetic_quality(
    sample: BenchmarkSample, config: EvalConfig, context
) -> MetricResult:
    return _vbench_metric(sample, config, context, "Aesthetic Quality")


def compute_motion_smoothness(
    sample: BenchmarkSample, config: EvalConfig, context
) -> MetricResult:
    return _vbench_metric(sample, config, context, "Motion Smoothness")


def compute_temporal_flickering(
    sample: BenchmarkSample, config: EvalConfig, context
) -> MetricResult:
    return _vbench_metric(sample, config, context, "Temporal Flickering")
