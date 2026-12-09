"""Formal Transparency Semantic Alignment (TSA-v7)."""
# Technical Supplement D.3 defines the semantic contracts and frozen 13-feature scoring head.

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from metric.core.types import BenchmarkSample, EvalConfig, MetricResult
from metric.core.video_io import (
    make_checkerboard,
    read_rgba_frames,
    render_aware_composite,
    sample_indices,
    srgb_to_linear,
)
from metric.metrics.common import result_error
from metric.metrics.tsa_specialized import tsa_anchor_structural_features
from metric.models.tsa_v7 import TSA_V7_FORMAL_VERSION, tsa_v7_score
from metric.tsa_anchors import DEFAULT_ANCHOR_PATH, load_tsa_anchors


HIGHER = "higher_is_better"
SUPPORTED_CONTRACTS = frozenset(
    {"transmissive_material", "diffuse_medium", "emissive_effect"}
)


def _srgb_to_lab(values):
    """Convert sRGB values in [0, 1] to CIE Lab (D65)."""

    import numpy as np

    linear = srgb_to_linear(values)
    matrix = np.asarray(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = np.einsum("...c,dc->...d", linear, matrix)
    xyz = xyz / np.asarray([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6.0 / 29.0
    transformed = np.where(
        xyz > delta**3,
        np.cbrt(np.maximum(xyz, 0.0)),
        xyz / (3.0 * delta**2) + 4.0 / 29.0,
    )
    fx, fy, fz = [transformed[..., index] for index in range(3)]
    return np.stack(
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)],
        axis=-1,
    )


def _delta_e76(first, second):
    import numpy as np

    delta = _srgb_to_lab(first) - _srgb_to_lab(second)
    return np.sqrt(np.sum(delta * delta, axis=-1))


def _quantized_background(rgb, alpha, background):
    """Render a background through the same 8-bit inspection pipeline."""

    import numpy as np

    zeros_rgb = np.zeros_like(rgb, dtype=np.float32)
    zeros_alpha = np.zeros_like(alpha, dtype=np.float32)
    return render_aware_composite(zeros_rgb, zeros_alpha, background)


def _frame_indices(alpha, sample_count: int, policy: str) -> list[int]:
    import numpy as np

    frame_count = int(alpha.shape[0])
    if policy == "uniform":
        return sample_indices(frame_count, sample_count)
    if policy != "most_visible":
        raise ValueError(f"unsupported tsa_frame_policy: {policy}")
    masses = np.mean(alpha[..., 0], axis=(1, 2))
    count = min(frame_count, max(1, int(sample_count)))
    strongest = np.argsort(-masses, kind="stable")[:count]
    return sorted(int(index) for index in strongest)


def tsa_analytic_observations(
    rgb,
    alpha,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Return deterministic RGB--Alpha compositing observations."""

    import numpy as np

    support_threshold = float(thresholds.get("tsa_support_threshold", 0.01))
    partial_low = float(thresholds.get("tsa_alpha_partial_low", 0.05))
    partial_high = float(thresholds.get("tsa_alpha_partial_high", 0.95))
    jnd = float(thresholds.get("tsa_delta_e_jnd", 2.3))
    tau_clip = float(thresholds.get("tsa_optical_depth_clip", 6.0))
    alpha_scalar = np.clip(alpha[..., 0], 0.0, 1.0)
    support = alpha_scalar > support_threshold
    support_count = int(support.sum())
    pixel_count = int(support.size)

    height, width = rgb.shape[1:3]
    tile = max(4, min(height, width) // 12)
    checker = make_checkerboard(height, width, low=0.2, high=0.8, tile=tile)
    inverse = 1.0 - checker
    backgrounds = {
        "black": (0.0, 0.0, 0.0),
        "white": (1.0, 1.0, 1.0),
        "checker": checker,
        "inverse_checker": inverse,
    }
    renders = {
        name: render_aware_composite(rgb, alpha, background)
        for name, background in backgrounds.items()
    }
    background_renders = {
        name: _quantized_background(rgb, alpha, background)
        for name, background in backgrounds.items()
    }
    foreground_deltas = np.stack(
        [_delta_e76(renders[name], background_renders[name]) for name in backgrounds],
        axis=0,
    )
    foreground_delta = np.max(foreground_deltas, axis=0)
    background_delta = _delta_e76(
        renders["checker"],
        renders["inverse_checker"],
    )

    if support_count:
        visible = foreground_delta[support] >= jnd
        responsive = background_delta[support] >= jnd
        partial = (alpha_scalar[support] >= partial_low) & (
            alpha_scalar[support] <= partial_high
        )
        values = alpha_scalar[support]
        tau = -np.log(np.maximum(1.0 - values, math.exp(-tau_clip)))
        foreground_visible_fraction = float(np.mean(visible))
        background_response_fraction = float(np.mean(responsive))
        simultaneous_mixture_fraction = float(np.mean(visible & responsive))
        partial_alpha_fraction = float(np.mean(partial))
        mean_alpha = float(np.mean(values))
        median_alpha = float(np.median(values))
        mean_optical_depth = float(np.mean(tau))
        optical_depth_std = float(np.std(tau))
        delta_foreground_p50 = float(np.quantile(foreground_delta[support], 0.50))
        delta_background_p50 = float(np.quantile(background_delta[support], 0.50))
    else:
        foreground_visible_fraction = 0.0
        background_response_fraction = 0.0
        simultaneous_mixture_fraction = 0.0
        partial_alpha_fraction = 0.0
        mean_alpha = 0.0
        median_alpha = 0.0
        mean_optical_depth = 0.0
        optical_depth_std = 0.0
        delta_foreground_p50 = 0.0
        delta_background_p50 = 0.0

    per_frame_support = np.mean(support, axis=(1, 2))
    per_frame_mass = np.mean(alpha_scalar, axis=(1, 2))
    return {
        "support_fraction": float(support_count / max(pixel_count, 1)),
        "foreground_visible_fraction": foreground_visible_fraction,
        "background_response_fraction": background_response_fraction,
        "simultaneous_mixture_fraction": simultaneous_mixture_fraction,
        "partial_alpha_fraction": partial_alpha_fraction,
        "mean_alpha_in_support": mean_alpha,
        "median_alpha_in_support": median_alpha,
        "mean_optical_depth_in_support": mean_optical_depth,
        "optical_depth_std_in_support": optical_depth_std,
        "foreground_delta_e76_p50": delta_foreground_p50,
        "background_response_delta_e76_p50": delta_background_p50,
        "frame_support_fraction": per_frame_support.astype(float).tolist(),
        "frame_alpha_mass": per_frame_mass.astype(float).tolist(),
        "support_threshold": support_threshold,
        "delta_e_jnd": jnd,
        "compositing_space": "linear_sRGB",
        "alpha_association": "straight_unassociated",
    }


def compute_tsa(
    sample: BenchmarkSample,
    config: EvalConfig,
    context=None,
) -> MetricResult:
    """Compute the frozen, human-aligned TSA-v7 score."""

    name = "TSA"
    try:
        contract = str(
            sample.prompt_metadata.get(
                "transparency_semantic_contract",
                "none",
            )
        ).strip()
        if contract not in SUPPORTED_CONTRACTS:
            raise ValueError(
                f"prompt has no supported transparency_semantic_contract: {contract!r}"
            )
        configured_version = str(config.vlm.get("tsa_version", TSA_V7_FORMAL_VERSION))
        if configured_version != TSA_V7_FORMAL_VERSION:
            raise ValueError(f"unsupported formal TSA version: {configured_version!r}")

        policy = str(sample.prompt_metadata.get("tsa_frame_policy", "uniform")).strip()
        full_batch = read_rgba_frames(sample.assets["rgba_frames"])
        frame_sample_count = int(config.vlm.get("tsa_anchor_sample_frames", 4))
        indices = _frame_indices(
            full_batch.alpha,
            frame_sample_count,
            policy,
        )
        rgb = full_batch.rgb[indices]
        alpha = full_batch.alpha[indices]
        observations = tsa_analytic_observations(
            rgb,
            alpha,
            config.thresholds,
        )

        configured_path = config.vlm.get("tsa_anchor_path")
        anchor_path = (
            Path(str(configured_path)) if configured_path else DEFAULT_ANCHOR_PATH
        )
        if not anchor_path.is_absolute():
            anchor_path = DEFAULT_ANCHOR_PATH.parents[1] / anchor_path
        anchors = load_tsa_anchors(anchor_path)
        try:
            anchor = anchors[sample.prompt_id]
        except KeyError as exc:
            raise ValueError(
                f"no frozen TSA semantic anchor for {sample.prompt_id}"
            ) from exc
        anchor.verify_prompt(sample.prompt)
        if anchor.semantic_contract != contract:
            raise ValueError(
                f"TSA anchor contract mismatch for {sample.prompt_id}: "
                f"{anchor.semantic_contract} != {contract}"
            )

        structure = tsa_anchor_structural_features(
            alpha,
            anchor,
            support_threshold=float(
                config.thresholds.get("tsa_support_threshold", 0.01)
            ),
        )
        details: dict[str, Any] = {
            "tsa_version": TSA_V7_FORMAL_VERSION,
            "transparency_semantic_contract": contract,
            "tsa_frame_policy": policy,
            "sampled_indices": indices,
            "observations": observations,
            "anchor": anchor.to_dict(),
            "anchor_path": str(anchor_path.resolve()),
            "structural_features": structure,
            "scoring_role": "prompt_conditioned_transparency_realization",
            "vlm": {
                "enabled": False,
                "reason": "formal_tsa_v7_uses_deterministic_rgba_evidence",
            },
        }
        score, scoring = tsa_v7_score(details)
        details["formal_scoring"] = scoring
        details["final_score"] = score
        details["construct_boundary"] = (
            "TSA scores realization of the requested transparency mechanism; "
            "general subject, action, and relation alignment remain TA."
        )
        return MetricResult(
            name=name,
            value=score,
            direction=HIGHER,
            status="ok",
            details=details,
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)
