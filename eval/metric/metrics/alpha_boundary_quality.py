"""Human-aligned boundary reliability and compositing-quality metrics."""
# Technical Supplement D.2 describes normal-based references, black/white composite residuals and temporal pooling.

from __future__ import annotations
from dataclasses import dataclass
from metric.core.types import BenchmarkSample, EvalConfig, MetricResult
from metric.core.video_io import read_rgba_frames, srgb_to_linear
from metric.metrics.alpha_lowlevel import (
    _alpha2d,
    _atc_motion_diagnostics,
    _atc_quality_from_error,
    _compute_atc_pair_errors,
    _gradient_boundary,
)
from metric.metrics.common import result_error, safe_mean

HIGHER = "higher_is_better"


@dataclass(frozen=True)
class BHILocalCompositeSettings:
    """Fixed, interpretable choices for the BHI local-reference metric."""

    normal_cone_degrees: float = 20.0
    minimum_alpha_gain: float = 0.08
    fallback_radius_px: float = 2.0
    coherence_radius_px: int = 2
    coherence_power: float = 1.0
    likelihood_power: float = 1.0
    minimum_reference_pixels: int = 128
    spatial_tail_fraction: float = 0.2
    spatial_tail_weight: float = 0.0
    temporal_reducer: str = "maximum"
    temporal_tail_fraction: float = 0.2
    temporal_tail_weight: float = 1.0
    oklab_jnd: float = 0.01
    score_half_error: float = 0.02


DEFAULT_BHI_LOCAL_COMPOSITE_SETTINGS = BHILocalCompositeSettings()


def bhi_settings_from_config(config: EvalConfig) -> BHILocalCompositeSettings:
    """Build the frozen BHI settings from the public evaluator config."""
    thresholds = config.thresholds
    return BHILocalCompositeSettings(
        normal_cone_degrees=float(thresholds["bhi_normal_cone_degrees"]),
        minimum_alpha_gain=float(thresholds["bhi_minimum_alpha_gain"]),
        fallback_radius_px=float(thresholds["bhi_local_fallback_radius_px"]),
        coherence_radius_px=int(thresholds["bhi_coherence_radius_px"]),
        coherence_power=float(thresholds["bhi_coherence_power"]),
        likelihood_power=float(thresholds["bhi_likelihood_power"]),
        minimum_reference_pixels=int(thresholds["bhi_min_reference_pixels"]),
        spatial_tail_fraction=0.2,
        spatial_tail_weight=0.0,
        temporal_reducer="maximum",
        temporal_tail_fraction=0.2,
        temporal_tail_weight=1.0,
        oklab_jnd=float(thresholds["bhi_oklab_jnd"]),
        score_half_error=float(thresholds["bhi_score_half_error"]),
    )


def _top_tail_mean(values, fraction: float) -> float | None:
    import math
    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return None
    count = max(1, int(math.ceil(array.size * float(fraction))))
    return float(np.partition(array, array.size - count)[-count:].mean())


def _linear_rgb_to_oklab(rgb):
    """Convert linear-light sRGB to OKLab without an external color package."""
    import numpy as np

    value = np.asarray(rgb, dtype=np.float32)
    red, green, blue = np.moveaxis(value, -1, 0)
    light_l = 0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue
    light_m = 0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue
    light_s = 0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue
    light_l = np.cbrt(np.maximum(light_l, 0.0))
    light_m = np.cbrt(np.maximum(light_m, 0.0))
    light_s = np.cbrt(np.maximum(light_s, 0.0))
    return np.stack(
        [
            0.2104542553 * light_l + 0.793617785 * light_m - 0.0040720468 * light_s,
            1.9779984951 * light_l - 2.428592205 * light_m + 0.4505937099 * light_s,
            0.0259040371 * light_l + 0.7827717662 * light_m - 0.808675766 * light_s,
        ],
        axis=-1,
    )


def _sample_plane(plane, y_coordinates, x_coordinates):
    from scipy.ndimage import map_coordinates

    return map_coordinates(
        plane,
        [y_coordinates, x_coordinates],
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )


def _normal_cone_reference(
    rgb_linear,
    alpha,
    y_coordinates,
    x_coordinates,
    *,
    max_distance: int,
    anchor_alpha: float,
    minimum_alpha_gain: float,
    cone_degrees: float,
):
    """Find the nearest high-Alpha color along a narrow inward-normal cone."""
    import cv2
    import numpy as np

    grad_x = cv2.Sobel(alpha.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(alpha.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    x_gradient = grad_x[y_coordinates, x_coordinates]
    y_gradient = grad_y[y_coordinates, x_coordinates]
    magnitude = np.hypot(x_gradient, y_gradient)
    normal_x = np.divide(
        x_gradient, magnitude, out=np.zeros_like(x_gradient), where=magnitude > 1e-06
    )
    normal_y = np.divide(
        y_gradient, magnitude, out=np.zeros_like(y_gradient), where=magnitude > 1e-06
    )
    edge_alpha = alpha[y_coordinates, x_coordinates]
    required_alpha = np.minimum(
        np.maximum(edge_alpha + float(minimum_alpha_gain), anchor_alpha), 0.995
    )
    references = np.zeros((len(y_coordinates), 3), dtype=np.float32)
    selected_alpha = np.zeros(len(y_coordinates), dtype=np.float32)
    selected_distance = np.full(len(y_coordinates), np.inf, dtype=np.float32)
    valid = np.zeros(len(y_coordinates), dtype=bool)
    height, width = alpha.shape
    theta = np.deg2rad(float(cone_degrees))
    angles = (0.0, -theta, theta)
    for radius in range(1, max(int(max_distance), 1) + 1):
        for angle in angles:
            cosine = float(np.cos(angle))
            sine = float(np.sin(angle))
            direction_x = normal_x * cosine - normal_y * sine
            direction_y = normal_x * sine + normal_y * cosine
            sample_x = x_coordinates + direction_x * radius
            sample_y = y_coordinates + direction_y * radius
            in_bounds = (
                (sample_x >= 0.0)
                & (sample_x <= width - 1)
                & (sample_y >= 0.0)
                & (sample_y <= height - 1)
                & (magnitude > 1e-06)
            )
            sampled_alpha = _sample_plane(alpha, sample_y, sample_x)
            choose = ~valid & in_bounds & (sampled_alpha >= required_alpha)
            if not choose.any():
                continue
            for channel in range(3):
                sampled = _sample_plane(rgb_linear[..., channel], sample_y, sample_x)
                references[choose, channel] = sampled[choose]
            selected_alpha[choose] = sampled_alpha[choose]
            selected_distance[choose] = float(radius)
            valid[choose] = True
        if valid.all():
            break
    return {
        "rgb": references,
        "valid": valid,
        "sample_alpha": selected_alpha,
        "distance": selected_distance,
        "normal_magnitude": magnitude,
    }


def _nearest_local_reference(
    rgb_linear,
    alpha,
    y_coordinates,
    x_coordinates,
    *,
    anchor_alpha: float,
    maximum_distance: float,
):
    """Small-radius fallback for curved or quantized contours."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    anchor = alpha >= anchor_alpha
    if not anchor.any():
        return {
            "rgb": np.zeros((len(y_coordinates), 3), dtype=np.float32),
            "valid": np.zeros(len(y_coordinates), dtype=bool),
            "distance": np.full(len(y_coordinates), np.inf, dtype=np.float32),
        }
    distance, indices = distance_transform_edt(~anchor, return_indices=True)
    selected_y = indices[0, y_coordinates, x_coordinates]
    selected_x = indices[1, y_coordinates, x_coordinates]
    selected_distance = distance[y_coordinates, x_coordinates]
    return {
        "rgb": rgb_linear[selected_y, selected_x],
        "valid": selected_distance <= float(maximum_distance),
        "distance": selected_distance.astype(np.float32),
    }


def _nearest_outer_reference(
    rgb_linear,
    alpha,
    y_coordinates,
    x_coordinates,
    *,
    outer_alpha: float,
    maximum_distance: float,
):
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    outer = alpha <= outer_alpha
    if not outer.any():
        return {
            "rgb": np.zeros((len(y_coordinates), 3), dtype=np.float32),
            "valid": np.zeros(len(y_coordinates), dtype=bool),
        }
    distance, indices = distance_transform_edt(~outer, return_indices=True)
    selected_y = indices[0, y_coordinates, x_coordinates]
    selected_x = indices[1, y_coordinates, x_coordinates]
    selected_distance = distance[y_coordinates, x_coordinates]
    return {
        "rgb": rgb_linear[selected_y, selected_x],
        "valid": selected_distance <= float(maximum_distance),
    }


def _frame_bhi_local_composite(
    rgb_srgb, alpha, config: EvalConfig, settings: BHILocalCompositeSettings
) -> dict:
    import cv2
    import numpy as np

    thresholds = config.thresholds
    support_threshold = float(thresholds["alpha_support"])
    alpha_low = float(thresholds["bhi_alpha_low"])
    alpha_high = float(thresholds["bhi_alpha_high"])
    anchor_alpha = float(thresholds["bhi_anchor_alpha"])
    outer_alpha = float(thresholds["bhi_outer_alpha"])
    boundary_radius = int(thresholds["bhi_boundary_radius_px"])
    minimum_boundary_area = float(thresholds["bhi_boundary_min_area"])
    boundary = _gradient_boundary(alpha, support_threshold, radius=boundary_radius)
    soft_boundary = boundary & (alpha > alpha_low) & (alpha < alpha_high)
    boundary_area = float(soft_boundary.mean())
    result = {
        "soft_boundary_area": boundary_area,
        "normal_reference_coverage": 0.0,
        "fallback_reference_coverage": 0.0,
        "reference_coverage": 0.0,
        "reference_pixel_count": 0,
        "outer_reference_coverage": 0.0,
        "affected_boundary_fraction": None,
        "confident_affected_boundary_fraction": None,
        "mean_composite_delta_before_jnd": None,
        "spatial_mean_error": None,
        "spatial_tail_error": None,
        "spatial_event_error": None,
        "evaluable": False,
    }
    if not soft_boundary.any() or boundary_area < minimum_boundary_area:
        return result
    y_coordinates, x_coordinates = np.nonzero(soft_boundary)
    rgb_linear = srgb_to_linear(rgb_srgb)
    height, width = alpha.shape
    max_reference_distance = max(
        int(thresholds["bhi_reference_min_radius_px"]),
        int(
            round(min(height, width) * float(thresholds["bhi_reference_radius_ratio"]))
        ),
    )
    normal = _normal_cone_reference(
        rgb_linear,
        alpha,
        y_coordinates,
        x_coordinates,
        max_distance=max_reference_distance,
        anchor_alpha=anchor_alpha,
        minimum_alpha_gain=settings.minimum_alpha_gain,
        cone_degrees=settings.normal_cone_degrees,
    )
    fallback = _nearest_local_reference(
        rgb_linear,
        alpha,
        y_coordinates,
        x_coordinates,
        anchor_alpha=anchor_alpha,
        maximum_distance=settings.fallback_radius_px,
    )
    use_fallback = ~normal["valid"] & fallback["valid"]
    reference_valid = normal["valid"] | use_fallback
    reference_rgb = normal["rgb"].copy()
    reference_rgb[use_fallback] = fallback["rgb"][use_fallback]
    count = max(len(y_coordinates), 1)
    normal_coverage = float(normal["valid"].sum() / count)
    fallback_coverage = float(use_fallback.sum() / count)
    reference_coverage = float(reference_valid.sum() / count)
    reference_pixel_count = int(reference_valid.sum())
    result.update(
        {
            "normal_reference_coverage": normal_coverage,
            "fallback_reference_coverage": fallback_coverage,
            "reference_coverage": reference_coverage,
            "reference_pixel_count": reference_pixel_count,
        }
    )
    if reference_pixel_count < int(settings.minimum_reference_pixels):
        return result
    outer = _nearest_outer_reference(
        rgb_linear,
        alpha,
        y_coordinates,
        x_coordinates,
        outer_alpha=outer_alpha,
        maximum_distance=max_reference_distance,
    )
    outer_coverage = float(outer["valid"].sum() / count)
    result["outer_reference_coverage"] = outer_coverage
    edge_rgb = rgb_linear[y_coordinates, x_coordinates]
    edge_alpha = alpha[y_coordinates, x_coordinates, None]
    clean_distance = np.mean(np.abs(edge_rgb - reference_rgb), axis=-1)
    black_hypothesis = edge_alpha * reference_rgb
    white_hypothesis = edge_alpha * reference_rgb + (1.0 - edge_alpha)
    halo_distance = np.minimum(
        np.mean(np.abs(edge_rgb - black_hypothesis), axis=-1),
        np.mean(np.abs(edge_rgb - white_hypothesis), axis=-1),
    )
    if outer["valid"].any():
        matte_hypothesis = (
            edge_alpha * reference_rgb + (1.0 - edge_alpha) * outer["rgb"]
        )
        matte_distance = np.mean(np.abs(edge_rgb - matte_hypothesis), axis=-1)
        halo_distance = np.where(
            outer["valid"], np.minimum(halo_distance, matte_distance), halo_distance
        )
    likelihood = np.clip(
        (clean_distance - halo_distance) / (clean_distance + halo_distance + 1e-08),
        0.0,
        1.0,
    )
    observed_black = edge_alpha * edge_rgb
    reference_black = edge_alpha * reference_rgb
    observed_white = observed_black + (1.0 - edge_alpha)
    reference_white = reference_black + (1.0 - edge_alpha)
    delta_black = np.linalg.norm(
        _linear_rgb_to_oklab(observed_black) - _linear_rgb_to_oklab(reference_black),
        axis=-1,
    )
    delta_white = np.linalg.norm(
        _linear_rgb_to_oklab(observed_white) - _linear_rgb_to_oklab(reference_white),
        axis=-1,
    )
    composite_delta = np.maximum(delta_black, delta_white)
    likelihood_map = np.zeros(alpha.shape, dtype=np.float32)
    validity_map = np.zeros(alpha.shape, dtype=np.float32)
    likelihood_map[y_coordinates, x_coordinates] = likelihood * reference_valid
    validity_map[y_coordinates, x_coordinates] = reference_valid
    radius = max(int(settings.coherence_radius_px), 0)
    if radius:
        kernel_size = 2 * radius + 1
        local_likelihood = cv2.boxFilter(
            likelihood_map,
            cv2.CV_32F,
            (kernel_size, kernel_size),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        local_count = cv2.boxFilter(
            validity_map,
            cv2.CV_32F,
            (kernel_size, kernel_size),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        coherence = np.divide(
            local_likelihood[y_coordinates, x_coordinates],
            local_count[y_coordinates, x_coordinates],
            out=np.zeros_like(likelihood),
            where=local_count[y_coordinates, x_coordinates] > 0.0,
        )
    else:
        coherence = np.ones_like(likelihood)
    weighted_delta = (
        composite_delta
        * np.power(likelihood, float(settings.likelihood_power))
        * np.power(coherence, float(settings.coherence_power))
    )
    perceptual_error = np.maximum(weighted_delta - float(settings.oklab_jnd), 0.0)
    valid_values = perceptual_error[reference_valid]
    valid_delta = weighted_delta[reference_valid]
    if not valid_values.size:
        return result
    spatial_mean = float(valid_values.mean())
    spatial_tail = _top_tail_mean(valid_values, settings.spatial_tail_fraction)
    spatial_event = float(
        (1.0 - settings.spatial_tail_weight) * spatial_mean
        + settings.spatial_tail_weight * float(spatial_tail or 0.0)
    )
    affected = valid_values > 0.0
    confident = (
        likelihood[reference_valid]
        >= float(thresholds["bhi_halo_likelihood_threshold"])
    ) & affected
    result.update(
        {
            "affected_boundary_fraction": float(affected.mean()),
            "confident_affected_boundary_fraction": float(confident.mean()),
            "mean_composite_delta_before_jnd": float(valid_delta.mean()),
            "spatial_mean_error": spatial_mean,
            "spatial_tail_error": spatial_tail,
            "spatial_event_error": spatial_event,
            "evaluable": True,
        }
    )
    return result


def compute_bhi_local_composite(
    sample: BenchmarkSample,
    config: EvalConfig,
    context=None,
    *,
    settings: BHILocalCompositeSettings | None = None,
) -> MetricResult:
    """Measure coherent, compositing-visible matte contamination at contours."""
    del context
    name = "BHI"
    if settings is None:
        settings = bhi_settings_from_config(config)
    try:
        batch = read_rgba_frames(sample.assets["rgba_frames"])
        frame_diagnostics: list[dict] = []
        frame_errors: list[float] = []
        for frame_index in range(len(batch.rgb)):
            diagnostic = _frame_bhi_local_composite(
                batch.rgb[frame_index],
                _alpha2d(batch.alpha[frame_index]),
                config,
                settings,
            )
            diagnostic["frame_index"] = frame_index
            frame_diagnostics.append(diagnostic)
            if (
                diagnostic["evaluable"]
                and diagnostic["spatial_event_error"] is not None
            ):
                frame_errors.append(float(diagnostic["spatial_event_error"]))
        temporal_mean = safe_mean(frame_errors)
        if not frame_errors:
            temporal_tail = None
            raw_error = None
        elif settings.temporal_reducer == "maximum":
            temporal_tail = max(frame_errors)
            raw_error = temporal_tail
        elif settings.temporal_reducer == "top_tail_mean":
            temporal_tail = _top_tail_mean(
                frame_errors, settings.temporal_tail_fraction
            )
            raw_error = float(
                (1.0 - settings.temporal_tail_weight) * float(temporal_mean)
                + settings.temporal_tail_weight * float(temporal_tail)
            )
        else:
            raise ValueError(
                f"Unknown BHI temporal reducer: {settings.temporal_reducer}"
            )
        quality = (
            None
            if raw_error is None
            else float(
                2.0 ** (-raw_error / max(float(settings.score_half_error), 1e-08))
            )
        )
        valid_frame_ratio = float(len(frame_errors) / max(len(batch.rgb), 1))
        evaluable = bool(
            quality is not None
            and valid_frame_ratio
            >= float(config.thresholds["bhi_min_valid_frame_ratio"])
        )
        value = quality if evaluable else None
        details = {
            "definition": "raw_rgba_local_composite_halo_v2",
            "asset_source": "lossless_rgba_frames_only",
            "raw_error": raw_error,
            "quality_score": quality,
            "final_score": value,
            "evaluable": evaluable,
            "valid_frame_ratio": valid_frame_ratio,
            "evaluable_frames": len(frame_errors),
            "total_frames": len(batch.rgb),
            "reference_model": "nearest_high_alpha_sample_in_inward_normal_cone",
            "fallback_policy": "nearest_high_alpha_only_within_fixed_local_radius",
            "perceptual_observation": "maximum_oklab_residual_on_black_and_white_composites",
            "contamination_hypotheses": "black_matte_white_matte_local_exterior_matte",
            "spatial_reducer": {
                "type": "boundary_mean"
                if settings.spatial_tail_weight == 0.0
                else "mean_plus_top_tail",
                "tail_fraction": settings.spatial_tail_fraction,
                "tail_weight": settings.spatial_tail_weight,
                "local_coherence_radius_px": settings.coherence_radius_px,
            },
            "temporal_reducer": {
                "type": settings.temporal_reducer,
                "tail_fraction": settings.temporal_tail_fraction,
                "tail_weight": settings.temporal_tail_weight,
            },
            "minimum_reference_pixels_per_frame": settings.minimum_reference_pixels,
            "reference_coverage_is_diagnostic_only": True,
            "jnd": settings.oklab_jnd,
            "score_half_error": settings.score_half_error,
            "mean_normal_reference_coverage": safe_mean(
                [frame["normal_reference_coverage"] for frame in frame_diagnostics]
            ),
            "mean_fallback_reference_coverage": safe_mean(
                [frame["fallback_reference_coverage"] for frame in frame_diagnostics]
            ),
            "mean_reference_coverage": safe_mean(
                [frame["reference_coverage"] for frame in frame_diagnostics]
            ),
            "mean_outer_reference_coverage": safe_mean(
                [frame["outer_reference_coverage"] for frame in frame_diagnostics]
            ),
            "affected_boundary_fraction": safe_mean(
                [
                    frame["affected_boundary_fraction"]
                    for frame in frame_diagnostics
                    if frame["affected_boundary_fraction"] is not None
                ]
            ),
            "frames": frame_diagnostics,
        }
        return MetricResult(
            name=name,
            value=value,
            direction=HIGHER,
            status="ok" if evaluable else "skipped",
            details=details,
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)
