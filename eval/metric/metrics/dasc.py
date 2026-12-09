"""Directed dynamic-Alpha event fidelity (DASC)."""
# Technical Supplement D.4 defines the event families and the direction, extent and temporal checks.

from __future__ import annotations

from metric.core.types import BenchmarkSample, EvalConfig, MetricResult
from metric.core.video_io import read_rgba_frames
from metric.metrics.common import result_error, safe_mean


HIGHER = "higher_is_better"


def _clip01(value: float) -> float:
    import numpy as np

    return float(np.clip(value, 0.0, 1.0))


def _smoothstep(edge0: float, edge1: float, value: float) -> float:
    if edge1 <= edge0:
        return 1.0 if value >= edge1 else 0.0
    x = _clip01((value - edge0) / (edge1 - edge0))
    return float(x * x * (3.0 - 2.0 * x))


def _descending_gate(value: float, warn: float, fail: float) -> float:
    if value <= warn:
        return 1.0
    if value >= fail:
        return 0.0
    return _clip01(1.0 - (value - warn) / max(fail - warn, 1e-8))


def _occupancy_gate(area_fraction: float, config: EvalConfig) -> float:
    return _descending_gate(
        area_fraction,
        float(config.thresholds["occupancy_warn"]),
        float(config.thresholds["occupancy_fail"]),
    )


def _largest_component_ratio(mask):
    import cv2

    area = int(mask.sum())
    if area == 0:
        return 0.0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype("uint8"), connectivity=8
    )
    if len(stats) <= 1:
        return 0.0
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return largest / max(area, 1)


def _directional_event_score(
    values, gamma: float, direction: float = 1.0
) -> dict[str, float]:
    """Score robust endpoint progress, directionality, and temporal extent.

    Unlike a global rank correlation, this remains continuous when an event is
    imperfectly monotone and distinguishes a late one-frame jump from a change
    that is visibly distributed through the clip.
    """

    import numpy as np

    oriented = float(direction) * np.asarray(values, dtype=np.float64)
    if oriented.size < 2:
        return {
            "score": 0.0,
            "gain": 0.0,
            "amplitude": 0.0,
            "directionality": 0.0,
            "temporal_extent": 0.0,
        }
    window = max(1, int(round(oriented.size * 0.20)))
    start = float(oriented[:window].mean())
    end = float(oriented[-window:].mean())
    gain = end - start
    amplitude = float(np.clip(max(gain, 0.0) / max(float(gamma), 1e-8), 0.0, 1.0))
    differences = np.diff(oriented)
    total_variation = float(np.abs(differences).sum())
    directionality = float(
        np.clip(max(gain, 0.0) / max(total_variation, 1e-8), 0.0, 1.0)
    )
    if gain > 1e-8:
        progress = np.clip((oriented - start) / gain, 0.0, 1.0)
        intermediate_fraction = float(((progress > 0.10) & (progress < 0.90)).mean())
        temporal_extent = _smoothstep(0.10, 0.50, intermediate_fraction)
    else:
        temporal_extent = 0.0
    score = float(amplitude * (0.70 * directionality + 0.30 * temporal_extent))
    return {
        "score": _clip01(score),
        "gain": float(max(gain, 0.0)),
        "amplitude": amplitude,
        "directionality": directionality,
        "temporal_extent": temporal_extent,
    }


def _transient_peak_score(values, gamma: float) -> dict[str, float]:
    """Score a directed rise that may legitimately fall again at event end."""

    import numpy as np

    sequence = np.asarray(values, dtype=np.float64)
    if sequence.size < 3:
        return {
            "score": 0.0,
            "peak_index": 0.0,
            "peak_gain": 0.0,
            "amplitude": 0.0,
            "rise_quality": 0.0,
        }
    window = max(1, int(round(sequence.size * 0.20)))
    baseline = float(sequence[:window].mean())
    # Exclude the first frame: an already-fragmented object is not evidence
    # that fragmentation developed during the requested dissolve.
    peak_index = 1 + int(np.argmax(sequence[1:]))
    peak_gain = max(float(sequence[peak_index] - baseline), 0.0)
    amplitude = float(np.clip(peak_gain / max(float(gamma), 1e-8), 0.0, 1.0))
    rise = _directional_event_score(sequence[: peak_index + 1], gamma, 1.0)
    score = float(rise["score"])
    return {
        "score": _clip01(score),
        "peak_index": float(peak_index),
        "peak_gain": peak_gain,
        "amplitude": amplitude,
        "rise_quality": float(rise["score"]),
    }


def _dasc_partial_cycle_stage_evidence(
    mass,
    area,
    gamma: dict[str, float],
) -> dict[str, float | dict[str, float]]:
    """Grade the closer phase when an appear-disappear cycle is incomplete."""

    import numpy as np

    def phase_evidence(values, scale: float) -> dict[str, float]:
        sequence = np.asarray(values, dtype=np.float64)
        window = max(1, int(round(sequence.size * 0.20)))
        start = float(sequence[:window].mean())
        end = float(sequence[-window:].mean())
        peak_index = int(np.argmax(sequence))
        peak = float(sequence[peak_index])
        rise = (
            float(np.clip((peak - start) / max(scale, 1e-8), 0.0, 1.0))
            if peak_index >= window
            else 0.0
        )
        fall = (
            float(np.clip((peak - end) / max(scale, 1e-8), 0.0, 1.0))
            if peak_index < sequence.size - window
            else 0.0
        )
        return {
            "start": start,
            "end": end,
            "peak": peak,
            "peak_index": float(peak_index),
            "rise_amplitude": rise,
            "fall_amplitude": fall,
        }

    mass_phase = phase_evidence(mass, float(gamma["mass"]))
    area_phase = phase_evidence(area, float(gamma["area"]))
    rise = 0.5 * (
        float(mass_phase["rise_amplitude"]) + float(area_phase["rise_amplitude"])
    )
    fall = 0.5 * (
        float(mass_phase["fall_amplitude"]) + float(area_phase["fall_amplitude"])
    )
    start_invisibility = float(
        np.clip(
            1.0 - 0.5 * (float(mass_phase["start"]) + float(area_phase["start"])),
            0.0,
            1.0,
        )
    )
    end_invisibility = float(
        np.clip(
            1.0 - 0.5 * (float(mass_phase["end"]) + float(area_phase["end"])),
            0.0,
            1.0,
        )
    )
    rise_evidence = float(rise * start_invisibility)
    fall_evidence = float(fall * end_invisibility)
    return {
        "score": max(rise_evidence, fall_evidence),
        "rise_evidence": rise_evidence,
        "fall_evidence": fall_evidence,
        "rise_amplitude": rise,
        "fall_amplitude": fall,
        "start_invisibility": start_invisibility,
        "end_invisibility": end_invisibility,
        "mass": mass_phase,
        "area": area_phase,
    }


def _flicker_event_score(
    mass, mean_pixel_change: float, gamma: float
) -> dict[str, float]:
    import numpy as np

    values = np.asarray(mass, dtype=np.float64)
    differences = np.diff(values)
    noise_floor = max(float(gamma) * 0.03, 1e-4)
    significant = differences[np.abs(differences) >= noise_floor]
    signs = np.sign(significant)
    reversal_count = int(np.sum(signs[1:] * signs[:-1] < 0)) if signs.size > 1 else 0
    reversal_score = _smoothstep(1.0, 3.0, float(reversal_count))
    total_variation = float(np.abs(differences).sum())
    net_change = float(abs(values[-1] - values[0])) if values.size else 0.0
    return_score = float(
        np.clip(1.0 - net_change / max(total_variation, 1e-8), 0.0, 1.0)
    )
    activity = float(np.clip(total_variation / max(2.0 * float(gamma), 1e-8), 0.0, 1.0))
    # Intentional flicker may be full on/off, so stronger visible modulation
    # must not become a worse flicker event.
    visible_change = _smoothstep(0.02, 0.10, mean_pixel_change)
    score = float(
        activity * visible_change * (0.60 * reversal_score + 0.40 * return_score)
    )
    return {
        "score": _clip01(score),
        "reversal_count": float(reversal_count),
        "reversal_score": reversal_score,
        "return_score": return_score,
        "activity": activity,
        "visible_change": visible_change,
        "mean_pixel_change": float(mean_pixel_change),
    }


def compute_dasc(
    sample: BenchmarkSample, config: EvalConfig, context=None
) -> MetricResult:
    name = "DASC"
    try:
        import numpy as np

        dynamic_type = str(
            sample.prompt_metadata.get("dynamic_alpha_type", "none")
        ).lower()
        if dynamic_type == "none":
            return MetricResult(
                name=name,
                value=None,
                direction=HIGHER,
                status="skipped",
                error="dynamic_alpha_type is none",
            )
        batch = read_rgba_frames(sample.assets["rgba_frames"])
        alpha = batch.alpha[..., 0]
        time = np.arange(alpha.shape[0], dtype=np.float64)
        support = alpha > config.thresholds["alpha_support"]
        optical_depth_clip = float(config.thresholds.get("tsa_optical_depth_clip", 6.0))
        signal_model = str(sample.prompt_metadata.get("dasc_signal_model", "none"))

        # DASC measures whether the requested Alpha event happens. Use one
        # temporal Alpha event envelope for every frame.
        # This removes image-area bias: a small portal that completes the same
        # fade as a large portal receives the same event evidence.
        event_envelope = np.any(support, axis=0)
        if event_envelope.any():
            analysis_region = event_envelope
        else:
            # No event is still an evaluable zero.  A non-empty analysis
            # region keeps the descriptor series well-defined.
            analysis_region = np.ones_like(alpha[0], dtype=bool)
        regions = [analysis_region for _ in range(alpha.shape[0])]
        target_detection_status = "not_used_by_definition"
        leakage_values = []
        leakage_gate = 1.0
        occupancy_series = support.mean(axis=(1, 2))
        occupancy = float(
            np.quantile(
                occupancy_series,
                config.thresholds["dasc_occupancy_quantile"],
            )
        )
        occupancy_mean = float(occupancy_series.mean())
        occupancy_max = float(occupancy_series.max())
        occupancy_gate = _occupancy_gate(occupancy, config)

        mass = []
        area = []
        peak = []
        density = []
        spread = []
        entropy = []
        fragment = []
        optical_depth_mass = []
        height, width = alpha.shape[1:3]
        yy, xx = np.indices((height, width))
        if event_envelope.any():
            event_y, event_x = np.nonzero(event_envelope)
            event_height = int(event_y.max() - event_y.min() + 1)
            event_width = int(event_x.max() - event_x.min() + 1)
            event_diagonal = float(
                (event_height * event_height + event_width * event_width) ** 0.5
            )
        else:
            event_diagonal = float((height * height + width * width) ** 0.5)
        for frame_alpha, frame_support, region in zip(alpha, support, regions):
            region_values = frame_alpha[region]
            region_support = frame_support & region
            if region_values.size == 0:
                mass.append(0.0)
                area.append(0.0)
                peak.append(0.0)
                density.append(0.0)
                spread.append(0.0)
                entropy.append(0.0)
                fragment.append(0.0)
                optical_depth_mass.append(0.0)
                continue
            frame_alpha_region = np.where(region, frame_alpha, 0.0)
            mass_value = float(region_values.mean())
            area_value = float(region_support.sum() / max(region.sum(), 1))
            peak_value = float(np.percentile(region_values, 95))
            mass.append(mass_value)
            area.append(area_value)
            peak.append(peak_value)
            optical_depth_values = -np.log(
                np.maximum(1.0 - region_values, np.exp(-optical_depth_clip))
            )
            optical_depth_mass.append(float(optical_depth_values.mean()))
            density.append(float(mass_value / (area_value + 1e-8)))
            total = float(frame_alpha_region.sum())
            if total <= 1e-8:
                spread.append(0.0)
                entropy.append(0.0)
                fragment.append(0.0)
                continue
            cx = float((frame_alpha_region * xx).sum() / total)
            cy = float((frame_alpha_region * yy).sum() / total)
            distance2 = (xx - cx) ** 2 + (yy - cy) ** 2
            spread.append(
                float(
                    ((frame_alpha_region * distance2).sum() / total) ** 0.5
                    / max(event_diagonal, 1e-8)
                )
            )
            p = region_values / (float(region_values.sum()) + 1e-8)
            entropy.append(
                float(
                    -(p * np.log(p + 1e-8)).sum() / np.log(max(region_values.size, 2))
                )
            )
            fragment.append(float(1.0 - _largest_component_ratio(region_support)))

        mass = np.asarray(mass, dtype=np.float64)
        area = np.asarray(area, dtype=np.float64)
        peak = np.asarray(peak, dtype=np.float64)
        density = np.asarray(density, dtype=np.float64)
        spread = np.asarray(spread, dtype=np.float64)
        entropy = np.asarray(entropy, dtype=np.float64)
        fragment = np.asarray(fragment, dtype=np.float64)
        optical_depth_mass = np.asarray(optical_depth_mass, dtype=np.float64)

        gamma = config.dasc_gamma
        event_components = {}

        def directional(label, values, gamma_key, direction=1.0):
            component = _directional_event_score(
                values, gamma[gamma_key], direction=direction
            )
            event_components[label] = component
            return component["score"]

        if dynamic_type == "appearing":
            base_value = 0.5 * directional("mass_up", mass, "mass") + 0.5 * directional(
                "area_up", area, "area"
            )
        elif dynamic_type == "disappearing":
            base_value = 0.5 * directional(
                "mass_down", mass, "mass", -1.0
            ) + 0.5 * directional("area_down", area, "area", -1.0)
        elif dynamic_type == "expanding":
            base_value = 0.5 * directional("area_up", area, "area") + 0.5 * directional(
                "spread_up", spread, "spread"
            )
        elif dynamic_type == "dispersing":
            spread_up = directional("spread_up", spread, "spread")
            entropy_up = directional("entropy_up", entropy, "entropy")
            density_down = directional("density_down", density, "density", -1.0)
            peak_down = directional("peak_down", peak, "peak", -1.0)
            structure = float((7.0 * spread_up + 5.0 * entropy_up) / 12.0)
            attenuation = float((5.0 * density_down + 3.0 * peak_down) / 8.0)
            base_value = float(structure * (0.5 + 0.5 * attenuation))
            event_components["dispersal_structure"] = {
                "score": structure,
                "spread_weight": 7.0 / 12.0,
                "entropy_weight": 5.0 / 12.0,
            }
            event_components["attenuation_support"] = {
                "score": attenuation,
                "density_weight": 5.0 / 8.0,
                "peak_weight": 3.0 / 8.0,
            }
            event_components["structured_event_aggregation"] = {
                "primary": "dispersal_structure",
                "modifier": "attenuation_support",
                "modifier_floor": 0.5,
                "score": base_value,
            }
        elif dynamic_type == "dissolving":
            fragmentation = _transient_peak_score(fragment, gamma["fragment"])
            event_components["fragmentation_peak"] = fragmentation
            entropy_peak = _transient_peak_score(
                entropy,
                gamma["entropy"],
            )
            event_components["entropy_peak"] = entropy_peak
            mass_down = directional("mass_down", mass, "mass", -1.0)
            peak_down = directional("peak_down", peak, "peak", -1.0)
            breakup = max(
                float(fragmentation["score"]),
                float(entropy_peak["score"]),
            )
            fading = float((4.0 * mass_down + 3.0 * peak_down) / 7.0)
            base_value = float(breakup * (0.5 + 0.5 * fading))
            event_components["breakup_structure"] = {
                "score": breakup,
                "reducer": "maximum",
                "signals": "fragmentation_peak_or_entropy_peak",
            }
            event_components["fade_support"] = {
                "score": fading,
                "mass_weight": 4.0 / 7.0,
                "peak_weight": 3.0 / 7.0,
            }
            event_components["structured_event_aggregation"] = {
                "primary": "breakup_structure",
                "modifier": "fade_support",
                "modifier_floor": 0.5,
                "score": base_value,
            }
        elif dynamic_type == "flickering":
            # Normalize the temporal signal inside a persistent event envelope
            # so a small spark is not scored lower merely because it occupies
            # fewer image pixels. Requiring support in at least two frames
            # rejects a single corrupt full-frame mask without assuming event
            # size or shape.
            minimum_presence = max(2, int(np.ceil(len(alpha) * 0.10)))
            flicker_envelope = support.sum(axis=0) >= minimum_presence
            if not flicker_envelope.any():
                flicker_envelope = event_envelope
            local_mass = np.asarray(
                [
                    float(frame_alpha[flicker_envelope].mean())
                    if flicker_envelope.any()
                    else 0.0
                    for frame_alpha in alpha
                ],
                dtype=np.float64,
            )
            changes = []
            for index in range(len(alpha) - 1):
                if flicker_envelope.any():
                    changes.append(
                        float(
                            np.abs(alpha[index + 1] - alpha[index])[
                                flicker_envelope
                            ].mean()
                        )
                    )
            change = safe_mean(changes) or 0.0
            flicker = _flicker_event_score(local_mass, change, gamma["mass"])
            flicker["event_envelope_area"] = float(flicker_envelope.mean())
            flicker["event_envelope_minimum_presence_frames"] = float(minimum_presence)
            flicker["local_mass_series"] = [float(value) for value in local_mass]
            event_components["flicker"] = flicker
            base_value = flicker["score"]
        elif dynamic_type == "appear_disappear":
            peak_index = int(np.argmax(mass))
            if peak_index <= 0 or peak_index >= len(time) - 1:
                base_value = 0.0
                event_components["peak"] = {
                    "index": float(peak_index),
                    "interior_timing_gate": 0.0,
                }
            else:
                window = max(1, int(round(len(mass) * 0.20)))
                baseline_mass = float(mass[:window].mean())
                endpoint_mass = float(mass[-window:].mean())
                peak_mass = float(mass[peak_index])
                excursion = max(peak_mass - baseline_mass, 0.0)
                return_fraction = (
                    float(np.clip((peak_mass - endpoint_mass) / excursion, 0.0, 1.0))
                    if excursion > 1e-8
                    else 0.0
                )
                endpoint_invisibility = float(
                    np.clip(1.0 - max(baseline_mass, endpoint_mass), 0.0, 1.0)
                )
                endpoint_fidelity = float(return_fraction * endpoint_invisibility)
                event_components["endpoint_return"] = {
                    "baseline_mass": baseline_mass,
                    "peak_mass": peak_mass,
                    "endpoint_mass": endpoint_mass,
                    "return_fraction": return_fraction,
                    "endpoint_invisibility": endpoint_invisibility,
                    "score": endpoint_fidelity,
                }
                rise = 0.5 * directional(
                    "rise_mass", mass[: peak_index + 1], "mass"
                ) + 0.5 * directional("rise_area", area[: peak_index + 1], "area")
                fall = 0.5 * directional(
                    "fall_mass", mass[peak_index:], "mass", -1.0
                ) + 0.5 * directional("fall_area", area[peak_index:], "area", -1.0)
                edge_distance = float(
                    min(peak_index, len(time) - 1 - peak_index)
                    / max((len(time) - 1) * 0.5, 1.0)
                )
                timing_gate = _smoothstep(0.15, 0.50, edge_distance)
                event_components["peak"] = {
                    "index": float(peak_index),
                    "interior_timing_gate": timing_gate,
                }
                cycle_score = float(np.sqrt(max(rise * fall, 0.0)) * timing_gate)
                event_components["endpoint_return"][
                    "cycle_score_before_endpoint_fidelity"
                ] = cycle_score
                base_value = float(cycle_score * endpoint_fidelity)
            strict_completion_score = float(base_value)
            partial_stage = _dasc_partial_cycle_stage_evidence(
                mass,
                area,
                gamma,
            )
            partial_stage_weight = float(config.thresholds["dasc_partial_stage_weight"])
            base_value = float(
                strict_completion_score
                + partial_stage_weight
                * (1.0 - strict_completion_score)
                * float(partial_stage["score"])
            )
            event_components["partial_stage"] = partial_stage
            event_components["cycle_aggregation"] = {
                "strict_completion_score": strict_completion_score,
                "partial_stage_score": float(partial_stage["score"]),
                "partial_stage_weight": partial_stage_weight,
                "score": base_value,
            }
        else:
            return MetricResult(
                name=name,
                value=None,
                direction=HIGHER,
                status="skipped",
                error=f"unsupported dynamic_alpha_type: {dynamic_type}",
            )

        gate = float(leakage_gate * occupancy_gate)
        value = float(np.clip(base_value * gate, 0.0, 1.0))
        return MetricResult(
            name=name,
            value=value,
            direction=HIGHER,
            details={
                "dynamic_alpha_type": dynamic_type,
                "definition": "structured_event_mechanism_and_partial_cycle_v6",
                "routed_signal_model": signal_model,
                "formal_score_signal": "alpha_v6_structured_events",
                "signal_model_diagnostic_only": True,
                "optical_depth_clip": optical_depth_clip,
                "gamma": gamma,
                "event_components": event_components,
                "base_value": float(np.clip(base_value, 0.0, 1.0)),
                "event_quality": float(np.clip(base_value, 0.0, 1.0)),
                "gate": gate,
                "evaluability": 1.0,
                "evaluable": True,
                "degeneracy_gate": gate,
                "leakage_gate": leakage_gate,
                "occupancy_gate": occupancy_gate,
                "occupancy": occupancy,
                "occupancy_mean": occupancy_mean,
                "occupancy_max": occupancy_max,
                "occupancy_quantile": config.thresholds["dasc_occupancy_quantile"],
                "analysis_region": "temporal_alpha_event_envelope",
                "event_envelope_area": float(event_envelope.mean()),
                "event_envelope_diagonal_px": event_diagonal,
                "target_detection_status": target_detection_status,
                "leakage": safe_mean(leakage_values),
                "mass_series": [float(x) for x in mass],
                "area_series": [float(x) for x in area],
                "peak_series": [float(x) for x in peak],
                "density_series": [float(x) for x in density],
                "spread_series": [float(x) for x in spread],
                "entropy_series": [float(x) for x in entropy],
                "fragment_series": [float(x) for x in fragment],
                "optical_depth_mass_series": [float(x) for x in optical_depth_mass],
                "final_score": value,
            },
        )
    except Exception as exc:
        return result_error(name, HIGHER, exc)
