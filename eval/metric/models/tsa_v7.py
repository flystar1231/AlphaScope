"""Frozen human-aligned TSA-v7 feature mapping and scoring."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


TSA_V7_FORMAL_VERSION = "tsa_v7_human_aligned_v1"
TSA_V7_MODEL_PATH = Path(__file__).with_name("tsa_v7_formal.json")
TSA_V7_FEATURE_NAMES = (
    "structure::topology_evidence_strength",
    "structure::support_extent_median",
    "structure::support_fraction",
    "structure::alpha_mean_in_support",
    "structure::alpha_std_in_support",
    "structure::alpha_gradient_mean",
    "observation::foreground_visible_fraction",
    "observation::background_response_fraction",
    "observation::simultaneous_mixture_fraction",
    "observation::optical_depth_std_in_support",
    "derived::reuse_floor",
    "derived::carrier_support",
    "derived::partial_visible",
)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def tsa_v7_feature_vector(details: dict[str, Any]):
    """Return the exact frozen 13-dimensional TSA-v7 feature vector."""

    import numpy as np

    structure = details["structural_features"]
    observations = details["observations"]
    foreground = _finite_float(observations.get("foreground_visible_fraction"))
    background = _finite_float(observations.get("background_response_fraction"))
    support_extent = _finite_float(structure.get("support_extent_median"))
    partial = _finite_float(observations.get("partial_alpha_fraction"))
    values = {
        "structure::topology_evidence_strength": _finite_float(
            structure.get("topology_evidence_strength")
        ),
        "structure::support_extent_median": support_extent,
        "structure::support_fraction": _finite_float(structure.get("support_fraction")),
        "structure::alpha_mean_in_support": _finite_float(
            structure.get("alpha_mean_in_support")
        ),
        "structure::alpha_std_in_support": _finite_float(
            structure.get("alpha_std_in_support")
        ),
        "structure::alpha_gradient_mean": _finite_float(
            structure.get("alpha_gradient_mean")
        ),
        "observation::foreground_visible_fraction": foreground,
        "observation::background_response_fraction": background,
        "observation::simultaneous_mixture_fraction": _finite_float(
            observations.get("simultaneous_mixture_fraction")
        ),
        "observation::optical_depth_std_in_support": _finite_float(
            observations.get("optical_depth_std_in_support")
        ),
        "derived::reuse_floor": min(foreground, background),
        "derived::carrier_support": foreground * support_extent,
        "derived::partial_visible": partial * foreground,
    }
    return np.asarray(
        [values[name] for name in TSA_V7_FEATURE_NAMES],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class FrozenPairwiseModel:
    """Inference-only representation of the released pairwise TSA head."""

    feature_names: tuple[str, ...]
    mean: Any
    scale: Any
    weights: Any
    l2: float

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FrozenPairwiseModel":
        import numpy as np

        if payload.get("calibrator_version") != "tsa_pairwise_logistic_v1":
            raise ValueError("unsupported TSA calibrator version")
        if payload.get("feature_schema_version") != "tsa_calibrator_features_v1":
            raise ValueError("unsupported TSA feature schema version")
        return cls(
            feature_names=tuple(payload["feature_names"]),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            weights=np.asarray(payload["weights"], dtype=np.float64),
            l2=float(payload["l2"]),
        )

    def latent_score(self, features) -> float:
        import numpy as np

        vector = np.asarray(features, dtype=np.float64)
        return float(((vector - self.mean) / self.scale) @ self.weights)

    def pair_probability(self, left_features, right_features) -> float:
        import numpy as np

        delta = (
            np.asarray(left_features, dtype=np.float64)
            - np.asarray(right_features, dtype=np.float64)
        ) / self.scale
        logit = float(delta @ self.weights)
        return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit)))))


@lru_cache(maxsize=1)
def load_tsa_v7_model(
    path: str | Path = TSA_V7_MODEL_PATH,
) -> tuple[FrozenPairwiseModel, dict[str, Any]]:
    """Load and validate the frozen formal TSA-v7 model."""

    model_path = Path(path)
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    if payload.get("tsa_version") != TSA_V7_FORMAL_VERSION:
        raise ValueError(
            f"unsupported formal TSA model: {payload.get('tsa_version')!r}"
        )
    if not payload.get("formal_metric_enabled"):
        raise ValueError("formal TSA model artifact is not enabled")
    model = FrozenPairwiseModel.from_dict(payload)
    if model.feature_names != TSA_V7_FEATURE_NAMES:
        raise ValueError("formal TSA-v7 feature schema mismatch")
    return model, payload


def tsa_v7_score(
    details: dict[str, Any],
    *,
    model_path: str | Path = TSA_V7_MODEL_PATH,
) -> tuple[float, dict[str, Any]]:
    """Return the released per-output TSA score in [0, 1]."""

    model, payload = load_tsa_v7_model(model_path)
    vector = tsa_v7_feature_vector(details)
    latent = model.latent_score(vector)
    score = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, latent))))
    return float(score), {
        "tsa_version": TSA_V7_FORMAL_VERSION,
        "score_mapping": "sigmoid_against_frozen_training_centroid",
        "pairwise_preference_model": "sigmoid_latent_difference",
        "latent_score": float(latent),
        "feature_count": len(TSA_V7_FEATURE_NAMES),
        "human_alignment_accuracy_lopo": float(
            payload["human_validation"]["overall"]["strict_accuracy"]
        ),
        "formal_model_id": payload["formal_model_id"],
    }
