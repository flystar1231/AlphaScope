"""Configuration loading for the formal Metric Spec 1.23 evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from metric import EVALUATOR_VERSION, METRIC_SPEC_VERSION
from metric.core.types import EvalConfig


DEFAULT_CONFIG: dict[str, Any] = {
    "metric_spec_version": METRIC_SPEC_VERSION,
    "evaluator_version": EVALUATOR_VERSION,
    "sample_frames": 8,
    "thresholds": {
        "alpha_support": 0.05,
        "soft_alpha_high": 0.95,
        "atc_required_motion_norm": 0.0015,
        "atc_interior_erosion_px": 5,
        "atc_boundary_radius_px": 2,
        "atc_alpha_jnd": 0.01,
        "atc_boundary_error_half": 0.20,
        "atc_interior_error_half": 0.06,
        "atc_score_shape": 2.0,
        "atc_interior_temporal_tail_quantile": 0.95,
        "atc_interior_temporal_tail_weight": 1.0,
        "atc_flow_cycle_threshold_px": 1.5,
        "atc_rgb_correspondence_half_error": 0.10,
        "atc_flow_sampling_uncertainty_px": 0.5,
        "atc_boundary_spatial_tolerance_px": 2,
        "atc_internal_transition_radius_px": 2,
        "atc_interior_hole_max_area_ratio": 0.01,
        "bhi_alpha_low": 0.05,
        "bhi_alpha_high": 0.95,
        "bhi_anchor_alpha": 0.90,
        "bhi_outer_alpha": 0.01,
        "bhi_boundary_radius_px": 2,
        "bhi_reference_radius_ratio": 0.025,
        "bhi_reference_min_radius_px": 3,
        "bhi_boundary_min_area": 0.0005,
        "bhi_min_valid_frame_ratio": 0.50,
        "bhi_halo_likelihood_threshold": 0.50,
        "bhi_normal_cone_degrees": 20.0,
        "bhi_minimum_alpha_gain": 0.08,
        "bhi_local_fallback_radius_px": 2.0,
        "bhi_coherence_radius_px": 2,
        "bhi_coherence_power": 1.0,
        "bhi_likelihood_power": 1.0,
        "bhi_min_reference_pixels": 128,
        "bhi_oklab_jnd": 0.01,
        "bhi_score_half_error": 0.02,
        "occupancy_warn": 0.70,
        "occupancy_fail": 0.95,
        "dasc_occupancy_quantile": 0.90,
        "dasc_partial_stage_weight": 0.10,
        "tsa_support_threshold": 0.01,
        "tsa_alpha_partial_low": 0.05,
        "tsa_alpha_partial_high": 0.95,
        "tsa_delta_e_jnd": 2.3,
        "tsa_optical_depth_clip": 6.0,
    },
    "dasc_gamma": {
        "mass": 0.15,
        "area": 0.15,
        "peak": 0.25,
        "density": 0.25,
        "spread": 0.10,
        "entropy": 0.10,
        "fragment": 0.15,
    },
    "vlm": {
        "ta_judge_prompt_id": "ta_judge_v1",
        "naturalness_judge_prompt_id": "naturalness_judge_v2",
        "inspection_view_id": "black_white_split_v1",
        "tsa_version": "tsa_v7_human_aligned_v1",
        "tsa_anchor_path": "prompt/tsa_semantic_anchors_v1.json",
        "tsa_anchor_sample_frames": 4,
        "tsa_position_protocol": "deterministic_rgba_evidence_v1",
        "model_key": "qwen3_vl_8b",
        "dtype": "bfloat16",
        "input_mode": "timestamped_images",
        "do_sample": False,
        "max_new_tokens": 256,
    },
    "models": {
        "vbench_aesthetic_key": "vbench_aesthetic_quality",
        "vbench_motion_key": "vbench_motion_smoothness",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    path: Path | None = None,
    *,
    device: str = "cuda",
) -> EvalConfig:
    raw = dict(DEFAULT_CONFIG)
    if path is not None:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required when passing --config.") from exc
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        raw = deep_merge(raw, loaded)

    return EvalConfig(
        metric_spec_version=str(raw["metric_spec_version"]),
        evaluator_version=str(raw["evaluator_version"]),
        sample_frames=int(raw["sample_frames"]),
        thresholds={key: float(value) for key, value in raw["thresholds"].items()},
        dasc_gamma={key: float(value) for key, value in raw["dasc_gamma"].items()},
        vlm=dict(raw["vlm"]),
        models=dict(raw["models"]),
        device=device,
    )


def config_to_json(config: EvalConfig) -> dict[str, Any]:
    """Serialize the complete formal evaluator configuration."""

    return {
        "metric_spec_version": config.metric_spec_version,
        "evaluator_version": config.evaluator_version,
        "sample_frames": config.sample_frames,
        "thresholds": dict(config.thresholds),
        "dasc_gamma": dict(config.dasc_gamma),
        "vlm": dict(config.vlm),
        "models": dict(config.models),
        "device": config.device,
    }
