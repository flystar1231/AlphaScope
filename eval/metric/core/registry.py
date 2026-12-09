"""Metric registry and routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from metric.core.types import BenchmarkSample, EvalConfig, MetricResult
from metric.metrics.alpha_lowlevel import (
    compute_atc_boundary,
    compute_atc_interior,
    compute_bhi,
)
from metric.metrics.rgb_quality import (
    compute_aesthetic_quality,
    compute_motion_smoothness,
    compute_naturalness,
    compute_ta,
    compute_temporal_flickering,
)
from metric.metrics.dasc import compute_dasc
from metric.metrics.tsa import compute_tsa


MetricFn = Callable[[BenchmarkSample, EvalConfig, object], MetricResult]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    dimension: str
    direction: str
    fn: MetricFn
    value_range: tuple[float, float] = (0.0, 1.0)


METRICS: dict[str, MetricSpec] = {
    "ATC_interior": MetricSpec(
        "ATC_interior",
        "Low-level Alpha Reliability & Compositing Artifacts",
        "higher_is_better",
        compute_atc_interior,
    ),
    "ATC_boundary": MetricSpec(
        "ATC_boundary",
        "Low-level Alpha Reliability & Compositing Artifacts",
        "higher_is_better",
        compute_atc_boundary,
    ),
    "BHI": MetricSpec(
        "BHI",
        "Low-level Alpha Reliability & Compositing Artifacts",
        "higher_is_better",
        compute_bhi,
    ),
    "TSA": MetricSpec(
        "TSA",
        "Transparency Semantics",
        "higher_is_better",
        compute_tsa,
    ),
    "DASC": MetricSpec(
        "DASC", "Dynamic Alpha Semantics", "higher_is_better", compute_dasc
    ),
    "TA": MetricSpec(
        "TA", "Rendered RGB Video Quality", "higher_is_better", compute_ta
    ),
    "Naturalness": MetricSpec(
        "Naturalness",
        "Rendered RGB Video Quality",
        "higher_is_better",
        compute_naturalness,
    ),
    "Aesthetic Quality": MetricSpec(
        "Aesthetic Quality",
        "Rendered RGB Video Quality",
        "higher_is_better",
        compute_aesthetic_quality,
    ),
    "Motion Smoothness": MetricSpec(
        "Motion Smoothness",
        "Rendered RGB Video Quality",
        "higher_is_better",
        compute_motion_smoothness,
    ),
    "Temporal Flickering": MetricSpec(
        "Temporal Flickering",
        "Rendered RGB Video Quality",
        "higher_is_better",
        compute_temporal_flickering,
    ),
}


OFFICIAL_METRIC_NAMES = tuple(METRICS)


def canonical_metric_name(name: str) -> str:
    return name


def _canonical_unique(names: list[str]) -> list[str]:
    result: list[str] = []
    for name in names:
        canonical = canonical_metric_name(name)
        if canonical not in result:
            result.append(canonical)
    return result


def resolve_metric_names(selection: list[str]) -> list[str] | None:
    if not selection:
        return list(OFFICIAL_METRIC_NAMES)
    include_official = "all" in selection
    canonical = _canonical_unique([name for name in selection if name != "all"])
    unknown = [name for name in canonical if name not in METRICS]
    if unknown:
        raise ValueError(f"Unknown metric(s): {', '.join(unknown)}")
    if not include_official:
        return canonical
    return _canonical_unique([*OFFICIAL_METRIC_NAMES, *canonical])


def route_metrics(intended: list[str], requested: list[str] | None) -> list[str]:
    canonical_intended = _canonical_unique(intended)
    if requested is None:
        requested_set = set(OFFICIAL_METRIC_NAMES)
    else:
        requested_set = set(_canonical_unique(requested))
    names = [name for name in canonical_intended if name in requested_set]
    return [name for name in names if name in METRICS]
