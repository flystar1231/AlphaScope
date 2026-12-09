"""Shared dataclasses for AlphaVBench evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalConfig:
    metric_spec_version: str
    evaluator_version: str
    sample_frames: int
    thresholds: dict[str, float]
    dasc_gamma: dict[str, float]
    vlm: dict[str, Any]
    models: dict[str, Any]
    device: str = "cuda"


@dataclass(frozen=True)
class BenchmarkSample:
    prompt_id: str
    prompt: str
    prompt_metadata: dict[str, Any]
    generation_metadata: dict[str, Any]
    model_name: str
    assets: dict[str, Path]
    run_dir: Path
    load_error: str | None = None


@dataclass
class MetricResult:
    name: str
    value: float | None
    direction: str
    status: str = "ok"
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "value": self.value,
            "direction": self.direction,
            "status": self.status,
            "details": self.details,
        }
        if self.error:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrameBatch:
    rgb: Any
    alpha: Any
    paths: tuple[Path, ...]
