"""Formal low-level Alpha reliability metrics."""
# Technical Supplement D.1 gives the flow validity, interior and boundary masks, and temporal pooling rules for ATC-I and ATC-B.

from __future__ import annotations

from metric.core.types import BenchmarkSample, EvalConfig, MetricResult
from metric.core.video_io import read_rgba_frames
from metric.metrics.common import binary_dilate, binary_erode, result_error, safe_mean


HIGHER = "higher_is_better"


def _alpha2d(alpha_frame):
    return alpha_frame[..., 0]


def _to_gray_uint8(image):
    import cv2
    import numpy as np

    image_u8 = (image.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(image_u8, cv2.COLOR_RGB2GRAY)


def _backward_flow(frame_t, frame_next):
    import cv2

    gray_next = _to_gray_uint8(frame_next)
    gray_t = _to_gray_uint8(frame_t)
    return cv2.calcOpticalFlowFarneback(
        gray_next,
        gray_t,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def _gradient_boundary(alpha, support_threshold: float, radius: int = 2):
    import cv2
    import numpy as np

    support = alpha > support_threshold
    radius = max(int(radius), 1)
    contour_band = binary_dilate(support, radius) & ~binary_erode(support, radius)
    grad_x = cv2.Sobel(alpha.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(alpha.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    tau = float(np.quantile(grad, 0.9))
    # Strong internal Alpha gradients are not object boundaries. Restrict the
    # gradient supplement to the morphological contour neighborhood.
    strong_grad = (grad > max(tau, 1e-6)) & binary_dilate(contour_band, 1)
    return contour_band | strong_grad


def _remap_to_next(plane, backward_flow, interpolation, *, border_value: float = 0.0):
    """Remap a source-frame plane into next-frame coordinates."""

    import cv2
    import numpy as np

    height, width = plane.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    return cv2.remap(
        plane.astype(np.float32),
        grid_x + backward_flow[..., 0],
        grid_y + backward_flow[..., 1],
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(border_value),
    )


def _flow_in_bounds(backward_flow):
    import numpy as np

    height, width = backward_flow.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    source_x = grid_x + backward_flow[..., 0]
    source_y = grid_y + backward_flow[..., 1]
    return (
        (source_x >= 0.0)
        & (source_x <= width - 1)
        & (source_y >= 0.0)
        & (source_y <= height - 1)
    )


def _rgb_flow_alignment(
    source_rgb,
    target_rgb,
    config: EvalConfig,
    *,
    source_envelope=None,
    target_envelope=None,
) -> dict:
    """Estimate target-to-source motion from valid straight-RGB content.

    Straight RGB is undefined where Alpha is zero, and real generators may
    store arbitrary residual pixels there.  External filled Alpha envelopes
    may therefore be supplied only as RGB-validity masks. Alpha magnitude and
    internal holes never enter the flow signal. Forward/backward disagreement
    remains a per-pixel uncertainty and occlusion/no-correspondence mask.
    """

    import cv2
    import numpy as np

    source_view = np.asarray(source_rgb, dtype=np.float32)
    target_view = np.asarray(target_rgb, dtype=np.float32)
    uses_external_validity_mask = bool(
        source_envelope is not None and target_envelope is not None
    )
    if uses_external_validity_mask:
        source_view = np.full_like(source_view, 0.5)
        target_view = np.full_like(target_view, 0.5)
        source_valid = np.asarray(source_envelope, dtype=bool)
        target_valid = np.asarray(target_envelope, dtype=bool)
        # Apply one shared mask to both frames. Separate per-frame masks would
        # imprint the Alpha contour into RGB and let an Alpha-only contour
        # defect manufacture its own apparently valid motion.
        shared_valid = source_valid | target_valid
        source_view[shared_valid] = source_rgb[shared_valid]
        target_view[shared_valid] = target_rgb[shared_valid]

    backward = _backward_flow(source_view, target_view)
    forward = _backward_flow(target_view, source_view)
    sampled_forward_x = _remap_to_next(forward[..., 0], backward, cv2.INTER_LINEAR)
    sampled_forward_y = _remap_to_next(forward[..., 1], backward, cv2.INTER_LINEAR)
    cycle_error = np.sqrt(
        (backward[..., 0] + sampled_forward_x) ** 2
        + (backward[..., 1] + sampled_forward_y) ** 2
    )
    in_bounds = _flow_in_bounds(backward)
    cycle_threshold = float(config.thresholds["atc_flow_cycle_threshold_px"])
    reliable = in_bounds & (cycle_error <= cycle_threshold)
    warped_source = np.stack(
        [
            _remap_to_next(source_view[..., channel], backward, cv2.INTER_LINEAR)
            for channel in range(3)
        ],
        axis=-1,
    )
    photometric_error = np.mean(np.abs(target_view - warped_source), axis=-1)
    photometric_half_error = float(
        config.thresholds.get("atc_rgb_correspondence_half_error", 0.10)
    )
    photometric_confidence = 1.0 / (
        1.0 + (photometric_error / max(photometric_half_error, 1e-8)) ** 2
    )
    magnitude = np.sqrt(backward[..., 0] ** 2 + backward[..., 1] ** 2)
    return {
        "flow": backward,
        "cycle_error": cycle_error,
        "reliable": reliable,
        "in_bounds": in_bounds,
        "magnitude": magnitude,
        "cycle_consistent_ratio": float(reliable.mean()),
        "photometric_error": photometric_error,
        "photometric_confidence": photometric_confidence,
        "photometric_half_error": photometric_half_error,
        "uses_external_alpha_validity_mask": uses_external_validity_mask,
    }


def _filled_external_envelope(support):
    """Fill holes inside every external support contour."""

    import cv2
    import numpy as np

    filled = np.zeros(support.shape, dtype=np.uint8)
    contours, _ = cv2.findContours(
        support.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def _small_interior_holes(support, erosion_radius: int, max_area_ratio: float):
    """Select artifact-scale enclosed holes while excluding large semantic gaps."""

    import cv2
    import numpy as np

    envelope = _filled_external_envelope(support)
    core = binary_erode(envelope, max(int(erosion_radius), 1))
    candidates = core & ~support
    if not candidates.any():
        return np.zeros_like(support, dtype=bool), core
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8), connectivity=8
    )
    max_area = max(float(envelope.sum()) * float(max_area_ratio), 1.0)
    holes = np.zeros_like(support, dtype=bool)
    for label in range(1, count):
        if float(stats[label, cv2.CC_STAT_AREA]) <= max_area:
            holes |= labels == label
    return holes, core


def _weighted_rms(values, weights) -> float | None:
    import numpy as np

    denominator = float(np.asarray(weights, dtype=np.float64).sum())
    if denominator <= 1e-8:
        return None
    values64 = np.asarray(values, dtype=np.float64)
    weights64 = np.asarray(weights, dtype=np.float64)
    return float(np.sqrt((weights64 * values64 * values64).sum() / denominator))


def _weighted_rms_against_reference(values, weights, reference_weights) -> float | None:
    """Measure visible error density without extrapolating sparse evidence."""

    import numpy as np

    denominator = float(np.asarray(reference_weights, dtype=np.float64).sum())
    if denominator <= 1e-8:
        return None
    values64 = np.asarray(values, dtype=np.float64)
    weights64 = np.asarray(weights, dtype=np.float64)
    return float(np.sqrt((weights64 * values64 * values64).sum() / denominator))


def _weighted_mae_against_reference(values, weights, reference_weights) -> float | None:
    """Area-normalized visible error for persistent interior material."""

    import numpy as np

    denominator = float(np.asarray(reference_weights, dtype=np.float64).sum())
    if denominator <= 1e-8:
        return None
    values64 = np.asarray(values, dtype=np.float64)
    weights64 = np.asarray(weights, dtype=np.float64)
    return float((weights64 * np.abs(values64)).sum() / denominator)


def _alpha_gradient_per_pixel(alpha):
    import numpy as np

    grad_y, grad_x = np.gradient(alpha.astype(np.float32))
    return np.sqrt(grad_x * grad_x + grad_y * grad_y)


def _external_boundary(envelope, radius: int):
    radius = max(int(radius), 1)
    return binary_dilate(envelope, radius) & ~binary_erode(envelope, radius)


def _boundary_temporal_event_pool(values: list[float]) -> float | None:
    """Retain the most visible spatially-supported contour event."""

    if not values:
        return None
    return float(max(values))


def _interior_temporal_event_pool(
    values: list[float], config: EvalConfig
) -> float | None:
    """Preserve a short, visible Alpha failure instead of averaging it away."""

    if not values:
        return None
    import math
    import numpy as np

    quantile = float(config.thresholds.get("atc_interior_temporal_tail_quantile", 0.95))
    weight = float(config.thresholds.get("atc_interior_temporal_tail_weight", 1.0))
    tail_count = max(1, int(math.ceil((1.0 - quantile) * len(values))))
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    tail_mean = float(ordered[-tail_count:].mean())
    return float((1.0 - weight) * ordered.mean() + weight * tail_mean)


def _atc_quality_from_error(
    error: float | None, half_error: float, shape: float
) -> float | None:
    """Map error continuously to quality without hard clamping."""

    if error is None:
        return None
    return float(
        1.0
        / (
            1.0
            + (max(float(error), 0.0) / max(float(half_error), 1e-8)) ** float(shape)
        )
    )


def _compute_atc_pair_errors(rgb, alpha, config: EvalConfig) -> dict:
    """Compute three-frame Alpha innovation on RGB material trajectories.

    A legitimate opacity evolution may have a non-zero first derivative.  The
    center frame is therefore predicted from both adjacent frames after RGB-
    only motion compensation.  The residual is a motion-compensated second
    temporal difference: smooth fades and coherent articulation remain valid,
    while one-frame Alpha impulses, flicker, and contour breathing remain.
    """

    import cv2
    import numpy as np

    threshold = float(config.thresholds["alpha_support"])
    erosion_radius = int(config.thresholds["atc_interior_erosion_px"])
    internal_transition_radius = int(
        config.thresholds.get("atc_internal_transition_radius_px", 2)
    )
    max_hole_area_ratio = float(config.thresholds["atc_interior_hole_max_area_ratio"])
    boundary_radius = int(config.thresholds["atc_boundary_radius_px"])
    jnd = float(config.thresholds["atc_alpha_jnd"])
    supports = [_alpha2d(frame) > threshold for frame in alpha]
    envelopes = [_filled_external_envelope(support) for support in supports]
    small_holes = [
        _small_interior_holes(
            support,
            erosion_radius=erosion_radius,
            max_area_ratio=max_hole_area_ratio,
        )[0]
        for support in supports
    ]
    boundaries = [
        _external_boundary(envelope, boundary_radius) for envelope in envelopes
    ]

    interior_errors: list[float] = []
    interior_conditional_errors: list[float] = []
    boundary_errors: list[float] = []
    interior_primary_pairs = 0
    boundary_primary_pairs = 0
    interior_region_coverages: list[float] = []
    boundary_region_coverages: list[float] = []
    pair_motion: list[float] = []
    alignment_pairs = []
    height, width = alpha.shape[1:3]
    diagonal = float((height * height + width * width) ** 0.5)

    for center in range(1, len(rgb) - 1):
        previous = center - 1
        following = center + 1
        previous_alignment = _rgb_flow_alignment(
            rgb[previous],
            rgb[center],
            config,
            source_envelope=envelopes[previous],
            target_envelope=envelopes[center],
        )
        following_alignment = _rgb_flow_alignment(
            rgb[following],
            rgb[center],
            config,
            source_envelope=envelopes[following],
            target_envelope=envelopes[center],
        )
        previous_flow = previous_alignment["flow"]
        following_flow = following_alignment["flow"]

        previous_alpha = _remap_to_next(
            _alpha2d(alpha[previous]), previous_flow, cv2.INTER_LINEAR
        )
        following_alpha = _remap_to_next(
            _alpha2d(alpha[following]), following_flow, cv2.INTER_LINEAR
        )
        center_alpha = _alpha2d(alpha[center])
        predicted_alpha = 0.5 * (previous_alpha + following_alpha)
        residual = np.abs(center_alpha - predicted_alpha)

        # A displacement error of sigma pixels creates approximately
        # |grad Alpha|*sigma apparent Alpha error.  Subtract that uncertainty
        # together with the perceptual Alpha JND instead of treating flow noise
        # as a model defect.
        flow_uncertainty = float(
            config.thresholds.get("atc_flow_sampling_uncertainty_px", 0.5)
        ) + 0.5 * (
            previous_alignment["cycle_error"] + following_alignment["cycle_error"]
        )
        tolerance = jnd + _alpha_gradient_per_pixel(center_alpha) * flow_uncertainty
        excess = np.maximum(residual - tolerance, 0.0)
        reliable = previous_alignment["reliable"] & following_alignment["reliable"]
        correspondence_weight = np.sqrt(
            previous_alignment["photometric_confidence"]
            * following_alignment["photometric_confidence"]
        ).astype(np.float32)

        boundary_tolerance_px = max(
            0,
            int(round(config.thresholds.get("atc_boundary_spatial_tolerance_px", 1.0))),
        )
        if boundary_tolerance_px > 0:
            kernel_size = 2 * boundary_tolerance_px + 1
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            predicted_min = cv2.erode(predicted_alpha.astype(np.float32), kernel)
            predicted_max = cv2.dilate(predicted_alpha.astype(np.float32), kernel)
            boundary_residual = np.maximum(
                np.maximum(center_alpha - predicted_max, predicted_min - center_alpha),
                0.0,
            )
        else:
            boundary_residual = residual
        boundary_excess = np.maximum(boundary_residual - tolerance, 0.0)

        previous_envelope = (
            _remap_to_next(envelopes[previous], previous_flow, cv2.INTER_NEAREST) > 0.5
        )
        following_envelope = (
            _remap_to_next(envelopes[following], following_flow, cv2.INTER_NEAREST)
            > 0.5
        )
        previous_support = (
            _remap_to_next(supports[previous], previous_flow, cv2.INTER_NEAREST) > 0.5
        )
        following_support = (
            _remap_to_next(supports[following], following_flow, cv2.INTER_NEAREST) > 0.5
        )
        previous_small_holes = (
            _remap_to_next(small_holes[previous], previous_flow, cv2.INTER_NEAREST)
            > 0.5
        )
        following_small_holes = (
            _remap_to_next(small_holes[following], following_flow, cv2.INTER_NEAREST)
            > 0.5
        )
        common_envelope = envelopes[center] & previous_envelope & following_envelope
        distance_to_outer_boundary = cv2.distanceTransform(
            common_envelope.astype(np.uint8), cv2.DIST_L2, 5
        )
        interior_reference_weight_map = np.clip(
            (distance_to_outer_boundary - 1.0) / max(float(erosion_radius - 1), 1.0),
            0.0,
            1.0,
        )
        interior_reference_weight = float(interior_reference_weight_map.sum())

        # Only compare material that exists in all three aligned frames. Large
        # openings and gaps can be genuine view-dependent geometry (for
        # example, a segmented ring rotating in depth); treating the filled
        # external envelope as material falsely labels those changes as Alpha
        # flicker. Erode the shared material track to remove interpolation at
        # internal topology boundaries.
        shared_material = supports[center] & previous_support & following_support
        stable_material = binary_erode(
            shared_material, max(internal_transition_radius, 0)
        )

        # A transient artifact-scale pinhole would disappear from the
        # three-frame material intersection. Add only small enclosed holes back
        # as explicit defect evidence; large semantic holes remain excluded.
        small_hole_evidence = (
            small_holes[center] | previous_small_holes | following_small_holes
        ) & common_envelope
        material_weight = (
            interior_reference_weight_map
            * stable_material.astype(np.float32)
            * reliable.astype(np.float32)
            * correspondence_weight
        )
        small_hole_weight = (
            interior_reference_weight_map
            * small_hole_evidence.astype(np.float32)
            * reliable.astype(np.float32)
            * correspondence_weight
        )
        interior_weight = np.maximum(material_weight, small_hole_weight)
        material_error = _weighted_mae_against_reference(
            excess, material_weight, interior_reference_weight_map
        )
        small_hole_error = _weighted_rms_against_reference(
            excess, small_hole_weight, interior_reference_weight_map
        )
        component_errors = [
            value for value in (material_error, small_hole_error) if value is not None
        ]
        interior_error = max(component_errors) if component_errors else None
        interior_conditional_error = _weighted_rms(excess, interior_weight)
        primary_interior = interior_error is not None
        if interior_error is not None:
            interior_errors.append(interior_error)
            interior_conditional_errors.append(interior_conditional_error or 0.0)
            interior_primary_pairs += 1
            interior_region_coverages.append(
                float(interior_weight.sum() / max(interior_reference_weight, 1e-8))
            )

        # Score the center frame's outer contour.  Unioning warped neighbor
        # contours would turn harmless sub-pixel flow error into a thick false
        # boundary band; either direction of real contour breathing still
        # changes Alpha on the two-sided center band.
        boundary_reference = boundaries[center]
        boundary_weight = (
            boundary_reference.astype(np.float32)
            * reliable.astype(np.float32)
            * correspondence_weight
        )
        boundary_error = _weighted_rms(boundary_excess, boundary_weight)
        primary_boundary = boundary_error is not None
        if boundary_error is not None:
            boundary_errors.append(boundary_error)
            boundary_primary_pairs += 1
            boundary_region_coverages.append(
                float(boundary_weight.sum() / max(float(boundary_reference.sum()), 1.0))
            )

        motion_values = np.concatenate(
            [
                previous_alignment["magnitude"][envelopes[center] & reliable],
                following_alignment["magnitude"][envelopes[center] & reliable],
            ]
        )
        motion_px = (
            float(np.percentile(motion_values, 90)) if motion_values.size else 0.0
        )
        pair_motion.append(float(motion_px / max(diagonal, 1e-8)))
        alignment_pairs.append(
            {
                "triplet_center_index": center,
                "method": "bidirectional_rgb_only_three_frame_prediction",
                "previous_cycle_consistent_ratio": previous_alignment[
                    "cycle_consistent_ratio"
                ],
                "following_cycle_consistent_ratio": following_alignment[
                    "cycle_consistent_ratio"
                ],
                "joint_cycle_consistent_ratio": float(reliable.mean()),
                "rgb_correspondence_confidence_mean": float(
                    correspondence_weight[reliable].mean()
                )
                if reliable.any()
                else 0.0,
                "motion_px_p90": motion_px,
                "interior_error": interior_error,
                "interior_material_error": material_error,
                "interior_small_hole_error": small_hole_error,
                "interior_conditional_error": interior_conditional_error,
                "boundary_error": boundary_error,
                "interior_primary_region": primary_interior,
                "boundary_primary_region": primary_boundary,
                "interior_effective_weight": float(interior_weight.sum()),
                "interior_reference_weight": interior_reference_weight,
                "interior_eligible_weight": float(
                    (
                        interior_reference_weight_map
                        * (stable_material | small_hole_evidence).astype(np.float32)
                    ).sum()
                ),
                "stable_material_pixels": int(stable_material.sum()),
                "small_hole_evidence_pixels": int(small_hole_evidence.sum()),
                "boundary_region_pixels": int(boundary_weight.sum()),
            }
        )

    expected_triplets = max(len(rgb) - 2, 0)
    evaluability_denominator = max(expected_triplets, 1)
    return {
        "interior_errors": interior_errors,
        "interior_conditional_errors": interior_conditional_errors,
        "boundary_errors": boundary_errors,
        "interior_raw_error": _interior_temporal_event_pool(interior_errors, config),
        "boundary_raw_error": _boundary_temporal_event_pool(boundary_errors),
        "interior_region_evaluability": float(
            interior_primary_pairs / evaluability_denominator
        ),
        "boundary_region_evaluability": float(
            boundary_primary_pairs / evaluability_denominator
        ),
        "interior_region_coverage": safe_mean(interior_region_coverages) or 0.0,
        "boundary_region_coverage": safe_mean(boundary_region_coverages) or 0.0,
        "pair_motion": pair_motion,
        "alignment_pairs": alignment_pairs,
        "expected_triplets": expected_triplets,
    }


def _motion_type(sample) -> str:
    return str(sample.prompt_metadata.get("motion_type", "")).strip().lower()


def _requires_motion(sample) -> bool:
    return _motion_type(sample) not in {"", "none", "static"}


def _atc_motion_diagnostics(
    sample, pair_motion: list[float], config: EvalConfig
) -> dict:
    """Report prompt-motion sufficiency without changing Alpha quality."""

    import numpy as np

    observed = safe_mean(pair_motion) or 0.0
    required = float(config.thresholds["atc_required_motion_norm"])
    if not _requires_motion(sample):
        motion_gap = 0.0
        motion_sufficiency = 1.0
    else:
        motion_gap = float(
            np.clip((required - observed) / max(required, 1e-8), 0.0, 1.0)
        )
        motion_sufficiency = float(1.0 - motion_gap)
    return {
        "motion_type": _motion_type(sample),
        "observed_motion": observed,
        "required_motion": required,
        "motion_gap": motion_gap,
        "motion_sufficiency": motion_sufficiency,
        "motion_gate_applied": False,
        "pair_motion": pair_motion,
    }


def _atc_result(
    name: str,
    sample: BenchmarkSample,
    config: EvalConfig,
    diagnostics: dict,
    *,
    region: str,
    raw_error_key: str,
    errors_key: str,
    evaluability_key: str,
    coverage_key: str,
    half_error_key: str,
    require_primary_region: bool = False,
) -> MetricResult:
    raw_error = diagnostics[raw_error_key]
    quality = _atc_quality_from_error(
        raw_error,
        float(config.thresholds[half_error_key]),
        float(config.thresholds["atc_score_shape"]),
    )
    motion = _atc_motion_diagnostics(sample, diagnostics["pair_motion"], config)
    has_primary_region = bool(diagnostics[evaluability_key] > 0.0)
    value = quality if has_primary_region or not require_primary_region else None
    if name == "ATC_interior":
        temporal_tail_quantile = float(
            config.thresholds["atc_interior_temporal_tail_quantile"]
        )
        temporal_tail_weight = float(
            config.thresholds["atc_interior_temporal_tail_weight"]
        )
        temporal_reducer = "top_tail_mean"
    else:
        temporal_tail_quantile = None
        temporal_tail_weight = None
        temporal_reducer = "maximum_spatially_supported_triplet_error"
    details = {
        "region": region,
        "raw_error": raw_error,
        "base_value": raw_error,
        "quality_score": quality,
        "conditional_score": quality,
        "motion_validity_gate": None,
        "region_evaluability": diagnostics[evaluability_key],
        "evaluability": diagnostics[evaluability_key],
        "region_coverage": diagnostics[coverage_key],
        "evaluable": bool(diagnostics[errors_key])
        and (has_primary_region or not require_primary_region),
        "final_score": value,
        "temporal_unit": "three_frame_center_prediction",
        "frame_triplets": len(diagnostics["alignment_pairs"]),
        "evaluated_triplets": len(diagnostics[errors_key]),
        "expected_frame_triplets": diagnostics["expected_triplets"],
        "pair_errors": diagnostics[errors_key],
        "pair_conditional_errors": (
            diagnostics["interior_conditional_errors"]
            if name == "ATC_interior"
            else None
        ),
        "score_mapping": {
            "type": "hill",
            "half_error": float(config.thresholds[half_error_key]),
            "shape": float(config.thresholds["atc_score_shape"]),
            "alpha_jnd": float(config.thresholds["atc_alpha_jnd"]),
            "temporal_reducer": temporal_reducer,
            "temporal_tail_quantile": temporal_tail_quantile,
            "temporal_tail_weight": temporal_tail_weight,
            "human_alignment_validated": True,
        },
        "event_support": (
            {
                "spatial_statistic": ("rgb_correspondence_weighted_boundary_rms"),
                "pixelwise_maximum_used": False,
                "alignment": ("bidirectional_rgb_only_three_frame_prediction"),
            }
            if name == "ATC_boundary"
            else None
        ),
        "interior_scoring_policy": (
            {
                "persistent_material_channel": "reference_area_normalized_mae",
                "small_enclosed_hole_channel": "reference_area_normalized_rms",
                "channel_reducer": "maximum",
                "large_semantic_holes_excluded": True,
                "internal_transition_radius_px": int(
                    config.thresholds["atc_internal_transition_radius_px"]
                ),
                "small_hole_max_area_ratio": float(
                    config.thresholds["atc_interior_hole_max_area_ratio"]
                ),
                "sparse_correspondence_extrapolated": False,
            }
            if name == "ATC_interior"
            else None
        ),
        "alignment": {
            "alpha_intensity_independent": True,
            "flow_signal": "straight_foreground_rgb_with_external_validity_mask",
            "alpha_usage": (
                "filled_external_envelopes_for_rgb_flow_validity; "
                "three_frame_shared_material_plus_small_enclosed_holes_for_scoring"
                if name == "ATC_interior"
                else "pairwise_union_of_filled_external_envelopes_as_shared_rgb_validity_mask"
            ),
            "fallback": None,
            "occlusion_policy": "exclude_pixels_without_bidirectional_rgb_correspondence",
            "uncertainty_model": "alpha_jnd_plus_alpha_gradient_times_flow_cycle_error",
            "correspondence_policy": "continuous_rgb_photometric_confidence_weighting",
            "boundary_profile_match_radius_px": float(
                config.thresholds.get("atc_boundary_spatial_tolerance_px", 0.0)
            ),
            "pairs": diagnostics["alignment_pairs"],
        },
        **motion,
    }
    status = "ok" if value is not None else "skipped"
    return MetricResult(
        name=name, value=value, direction=HIGHER, status=status, details=details
    )


def compute_atc_interior(
    sample: BenchmarkSample, config: EvalConfig, context=None
) -> MetricResult:
    """Score visible Alpha innovation on persistent interior material."""

    name = "ATC_interior"
    try:
        batch = read_rgba_frames(sample.assets["rgba_frames"])
        diagnostics = _compute_atc_pair_errors(batch.rgb, batch.alpha, config)
        return _atc_result(
            name,
            sample,
            config,
            diagnostics,
            region="rgb_trajectory_persistent_material_and_small_hole_innovation",
            raw_error_key="interior_raw_error",
            errors_key="interior_errors",
            evaluability_key="interior_region_evaluability",
            coverage_key="interior_region_coverage",
            half_error_key="atc_interior_error_half",
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)


def compute_atc_boundary(
    sample: BenchmarkSample, config: EvalConfig, context=None
) -> MetricResult:
    name = "ATC_boundary"
    try:
        batch = read_rgba_frames(sample.assets["rgba_frames"])
        diagnostics = _compute_atc_pair_errors(batch.rgb, batch.alpha, config)
        return _atc_result(
            name,
            sample,
            config,
            diagnostics,
            region="rgb_trajectory_external_contour_innovation",
            raw_error_key="boundary_raw_error",
            errors_key="boundary_errors",
            evaluability_key="boundary_region_evaluability",
            coverage_key="boundary_region_coverage",
            half_error_key="atc_boundary_error_half",
            require_primary_region=True,
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)


def compute_bhi(
    sample: BenchmarkSample,
    config: EvalConfig,
    context=None,
) -> MetricResult:
    """Score human-aligned, compositing-visible boundary contamination."""

    from metric.metrics.alpha_boundary_quality import (
        compute_bhi_local_composite,
    )

    return compute_bhi_local_composite(sample, config, context)
