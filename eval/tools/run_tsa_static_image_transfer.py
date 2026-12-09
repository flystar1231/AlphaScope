#!/usr/bin/env python3
"""Run the frozen TSA-v7 head as a static RGBA cross-format transfer.

This audit is intentionally narrower than the formal video leaderboard:

- it evaluates only the 60 static prompts whose transparency contracts are
  shared with the formal video prompt catalog;
- it reuses the frozen TSA-v7 weights without fitting on image-model outputs;
- it reports a canonical 512 px protocol for cross-model comparability and a
  native-resolution sensitivity result;
- it does not claim that image outputs provide a second human validation of
  TSA or validate any temporal metric.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metric.core.config import load_config
from metric import EVALUATOR_VERSION, METRIC_SPEC_VERSION
from metric.metrics.tsa import tsa_analytic_observations
from metric.metrics.tsa_specialized import tsa_anchor_structural_features
from metric.models.tsa_v7 import (
    TSA_V7_FORMAL_VERSION,
    load_tsa_v7_model,
    tsa_v7_feature_vector,
    tsa_v7_score,
)
from metric.tsa_anchors import load_tsa_anchors

IMAGE_PROMPTS = ROOT / "prompt/rgba_image_transfer_v1.csv"
VIDEO_PROMPTS = ROOT / "prompt/rgba_bench_core_v1_6.csv"
OUTPUT_DIR = (
    ROOT
    / (
        "evaluations/"
        f"metric_spec_{METRIC_SPEC_VERSION.replace('.', '_')}/"
        f"evaluator_{EVALUATOR_VERSION.replace('.', '_')}/audits"
    )
    / "tsa_static_image_transfer_v1_23_20260726"
)
MODELS = {
    "LayerDiffuse": ROOT / "media/image/LayerDiffuse",
    "AlphaVAE": ROOT / "media/image/AlphaVAE",
    "OmniAlpha": ROOT / "media/image/OmniAlpha",
}
DISPLAY_NAMES = {
    "LayerDiffuse": "LayerDiffuse (T2I, image-only)",
    "AlphaVAE": "AlphaVAE",
    "OmniAlpha": "OmniAlpha",
}
TSA_STATIC_CATEGORIES = {
    "transparent_material",
    "semi_transparent_volumetric_vfx",
}
PRIMARY_PROTOCOL = "canonical_512"
PROTOCOLS = ("canonical_512", "native")
CANONICAL_SIZE = 512
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20260726
SEMANTIC_METADATA_FIELDS = (
    "category",
    "subcategory",
    "content_type",
    "target_objects",
    "alpha_type",
    "object_alpha_binding",
    "multi_object",
    "background_constraint",
    "difficulty",
)


def _mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return float(np.mean(materialized)) if materialized else 0.0


def _quantile(values: Iterable[float], probability: float) -> float | None:
    materialized = list(values)
    return float(np.quantile(materialized, probability)) if materialized else None


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _source_video_id(image_prompt_id: str) -> str:
    suffix = int(image_prompt_id.rsplit("_", 1)[1])
    return f"rgba_full_{suffix:04d}"


def _validate_prompt_transfer(
    image_rows: list[dict[str, str]],
    video_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    video_by_id = {row["prompt_id"]: row for row in video_rows}
    selected = [row for row in image_rows if row["category"] in TSA_STATIC_CATEGORIES]
    if len(selected) != 60:
        raise ValueError(f"Expected 60 static TSA prompts, found {len(selected)}")
    for image_row in selected:
        source_id = _source_video_id(image_row["prompt_id"])
        try:
            video_row = video_by_id[source_id]
        except KeyError as exc:
            raise ValueError(f"Missing source video prompt {source_id}") from exc
        mismatches = [
            field
            for field in SEMANTIC_METADATA_FIELDS
            if image_row[field] != video_row[field]
        ]
        if mismatches:
            raise ValueError(
                f"Static prompt {image_row['prompt_id']} changes TSA semantic "
                f"metadata relative to {source_id}: {mismatches}"
            )
    return selected


def _read_rgba(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    with Image.open(path) as image:
        image.load()
        if image.mode != "RGBA":
            raise ValueError(f"Expected RGBA image, got {image.mode}: {path}")
        rgba = np.asarray(image, dtype=np.float32) / 255.0
    height, width = rgba.shape[:2]
    return rgba[..., :3], rgba[..., 3:4], width, height


def _apply_protocol(
    rgb: np.ndarray,
    alpha: np.ndarray,
    protocol: str,
) -> tuple[np.ndarray, np.ndarray]:
    if protocol == "native":
        return rgb, alpha
    if protocol != PRIMARY_PROTOCOL:
        raise ValueError(f"Unknown static TSA protocol: {protocol}")
    height, width = rgb.shape[:2]
    if height == CANONICAL_SIZE and width == CANONICAL_SIZE:
        return rgb, alpha
    resized_rgb = cv2.resize(
        rgb,
        (CANONICAL_SIZE, CANONICAL_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    resized_alpha = cv2.resize(
        alpha[..., 0],
        (CANONICAL_SIZE, CANONICAL_SIZE),
        interpolation=cv2.INTER_AREA,
    )[..., None]
    return resized_rgb.astype(np.float32), resized_alpha.astype(np.float32)


def evaluate() -> list[dict[str, Any]]:
    image_rows = _read_csv(IMAGE_PROMPTS)
    video_rows = _read_csv(VIDEO_PROMPTS)
    selected = _validate_prompt_transfer(image_rows, video_rows)
    video_by_id = {row["prompt_id"]: row for row in video_rows}
    anchors = load_tsa_anchors()
    config = load_config(device="cpu")
    rows: list[dict[str, Any]] = []

    for model, model_root in MODELS.items():
        for prompt in selected:
            prompt_id = prompt["prompt_id"]
            source_id = _source_video_id(prompt_id)
            anchor = anchors[source_id]
            anchor.verify_prompt(video_by_id[source_id]["prompt"])
            image_path = model_root / f"{prompt_id}.png"
            rgb_native, alpha_native, native_width, native_height = _read_rgba(
                image_path
            )
            for protocol in PROTOCOLS:
                rgb, alpha = _apply_protocol(rgb_native, alpha_native, protocol)
                rgb_batch = rgb[None, ...]
                alpha_batch = alpha[None, ...]
                observations = tsa_analytic_observations(
                    rgb_batch, alpha_batch, config.thresholds
                )
                structure = tsa_anchor_structural_features(
                    alpha_batch,
                    anchor,
                    support_threshold=float(
                        config.thresholds.get("tsa_support_threshold", 0.01)
                    ),
                )
                details = {
                    "anchor": anchor.to_dict(),
                    "structural_features": structure,
                    "observations": observations,
                    "vlm": {
                        "enabled": False,
                        "reason": "formal_tsa_v7_uses_frozen_deterministic_rgba_evidence",
                    },
                }
                score, scoring = tsa_v7_score(details)
                vector = tsa_v7_feature_vector(details)
                rows.append(
                    {
                        "protocol": protocol,
                        "model": model,
                        "prompt_id": prompt_id,
                        "source_video_prompt_id": source_id,
                        "prompt": prompt["prompt"],
                        "category": prompt["category"],
                        "subcategory": prompt["subcategory"],
                        "semantic_contract": anchor.semantic_contract,
                        "native_width": native_width,
                        "native_height": native_height,
                        "evaluation_width": int(rgb.shape[1]),
                        "evaluation_height": int(rgb.shape[0]),
                        "tsa": score,
                        "latent_score": scoring["latent_score"],
                        "support_fraction": structure["support_fraction"],
                        "support_extent_median": structure["support_extent_median"],
                        "alpha_mean_in_support": structure["alpha_mean_in_support"],
                        "alpha_std_in_support": structure["alpha_std_in_support"],
                        "alpha_gradient_mean": structure["alpha_gradient_mean"],
                        "foreground_visible_fraction": observations[
                            "foreground_visible_fraction"
                        ],
                        "background_response_fraction": observations[
                            "background_response_fraction"
                        ],
                        "simultaneous_mixture_fraction": observations[
                            "simultaneous_mixture_fraction"
                        ],
                        "optical_depth_std_in_support": observations[
                            "optical_depth_std_in_support"
                        ],
                        "feature_vector": json.dumps(
                            vector.astype(float).tolist(),
                            separators=(",", ":"),
                        ),
                    }
                )
    return rows


def _paired_bootstrap(
    differences: np.ndarray,
    *,
    rng: np.random.Generator,
) -> list[float]:
    count = len(differences)
    indices = rng.integers(0, count, size=(BOOTSTRAP_REPLICATES, count), endpoint=False)
    replicates = differences[indices].mean(axis=1)
    return [
        float(np.quantile(replicates, 0.025)),
        float(np.quantile(replicates, 0.975)),
    ]


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_protocol: dict[str, Any] = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for protocol in PROTOCOLS:
        protocol_rows = [row for row in rows if row["protocol"] == protocol]
        by_model: dict[str, Any] = {}
        score_by_model: dict[str, dict[str, float]] = {}
        for model in MODELS:
            model_rows = [row for row in protocol_rows if row["model"] == model]
            scores = [float(row["tsa"]) for row in model_rows]
            score_by_model[model] = {
                str(row["prompt_id"]): float(row["tsa"]) for row in model_rows
            }
            by_category = {}
            for category in sorted({str(row["category"]) for row in model_rows}):
                category_rows = [
                    row for row in model_rows if row["category"] == category
                ]
                by_category[category] = {
                    "count": len(category_rows),
                    "mean": _mean(float(row["tsa"]) for row in category_rows),
                }
            by_contract = {}
            for contract in sorted(
                {str(row["semantic_contract"]) for row in model_rows}
            ):
                contract_rows = [
                    row for row in model_rows if row["semantic_contract"] == contract
                ]
                by_contract[contract] = {
                    "count": len(contract_rows),
                    "mean": _mean(float(row["tsa"]) for row in contract_rows),
                }
            by_model[model] = {
                "count": len(model_rows),
                "mean": _mean(scores),
                "median": _quantile(scores, 0.5),
                "q25": _quantile(scores, 0.25),
                "q75": _quantile(scores, 0.75),
                "category": by_category,
                "contract": by_contract,
            }

        prompt_ids = sorted(
            set.intersection(*(set(values) for values in score_by_model.values()))
        )
        win_counts = Counter()
        for prompt_id in prompt_ids:
            values = {model: score_by_model[model][prompt_id] for model in MODELS}
            best = max(values.values())
            winners = [
                model for model, value in values.items() if abs(value - best) <= 1e-12
            ]
            for winner in winners:
                win_counts[winner] += 1.0 / len(winners)

        pairwise: dict[str, Any] = {}
        model_names = list(MODELS)
        for left_index, left in enumerate(model_names):
            for right in model_names[left_index + 1 :]:
                differences = np.asarray(
                    [
                        score_by_model[left][prompt_id]
                        - score_by_model[right][prompt_id]
                        for prompt_id in prompt_ids
                    ],
                    dtype=np.float64,
                )
                pairwise[f"{left} minus {right}"] = {
                    "prompt_count": len(differences),
                    "mean_difference": float(differences.mean()),
                    "paired_bootstrap_95": _paired_bootstrap(differences, rng=rng),
                    "left_win": int(np.sum(differences > 0)),
                    "tie": int(np.sum(differences == 0)),
                    "right_win": int(np.sum(differences < 0)),
                }

        means = {model: by_model[model]["mean"] for model in MODELS}
        by_protocol[protocol] = {
            "by_model": by_model,
            "ranking": sorted(means, key=means.get, reverse=True),
            "prompt_win_count": dict(win_counts),
            "pairwise": pairwise,
        }

    protocol_stability: dict[str, Any] = {}
    for model in MODELS:
        native = {
            str(row["prompt_id"]): float(row["tsa"])
            for row in rows
            if row["protocol"] == "native" and row["model"] == model
        }
        canonical = {
            str(row["prompt_id"]): float(row["tsa"])
            for row in rows
            if row["protocol"] == PRIMARY_PROTOCOL and row["model"] == model
        }
        prompt_ids = sorted(set(native) & set(canonical))
        native_values = np.asarray(
            [native[prompt_id] for prompt_id in prompt_ids], dtype=np.float64
        )
        canonical_values = np.asarray(
            [canonical[prompt_id] for prompt_id in prompt_ids],
            dtype=np.float64,
        )
        rank_correlation = float(
            np.corrcoef(_rankdata(native_values), _rankdata(canonical_values))[0, 1]
        )
        protocol_stability[model] = {
            "prompt_count": len(prompt_ids),
            "native_mean": float(native_values.mean()),
            "canonical_512_mean": float(canonical_values.mean()),
            "mean_shift_canonical_minus_native": float(
                (canonical_values - native_values).mean()
            ),
            "per_prompt_spearman": rank_correlation,
        }

    _, model_payload = load_tsa_v7_model()
    return {
        "audit_id": "tsa_static_image_transfer_v1_23_20260726",
        "metric_spec_version": METRIC_SPEC_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "formal_video_leaderboard": False,
        "cross_format_transfer": True,
        "metric": "TSA",
        "public_score_range": [0.0, 1.0],
        "direction": "higher_is_better",
        "tsa_version": TSA_V7_FORMAL_VERSION,
        "formal_model_id": model_payload["formal_model_id"],
        "frozen_head_refit_on_images": False,
        "image_human_labels_used": False,
        "prompt_catalog": str(IMAGE_PROMPTS.relative_to(ROOT)),
        "source_video_prompt_catalog": str(VIDEO_PROMPTS.relative_to(ROOT)),
        "model_count": len(MODELS),
        "generated_image_count": 150 * len(MODELS),
        "routed_prompt_count": 60,
        "scored_image_count_per_protocol": 60 * len(MODELS),
        "category_counts": dict(
            Counter(
                row["category"]
                for row in _read_csv(IMAGE_PROMPTS)
                if row["category"] in TSA_STATIC_CATEGORIES
            )
        ),
        "contract_counts": dict(
            Counter(
                row["semantic_contract"]
                for row in rows
                if row["protocol"] == PRIMARY_PROTOCOL
                and row["model"] == next(iter(MODELS))
            )
        ),
        "primary_protocol": {
            "name": PRIMARY_PROTOCOL,
            "canonical_width": CANONICAL_SIZE,
            "canonical_height": CANONICAL_SIZE,
            "interpolation": "OpenCV INTER_AREA applied independently to straight RGB and Alpha",
            "reason": (
                "models emit 512 and 1024 px images; a common input size "
                "prevents spatial finite-difference features from encoding "
                "native output resolution"
            ),
        },
        "sensitivity_protocol": "native",
        "bootstrap": {
            "unit": "prompt",
            "paired": True,
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
        },
        "protocols": by_protocol,
        "protocol_stability": protocol_stability,
        "scope": (
            "Evidence that the frozen frame-local TSA construct can diagnose "
            "text-to-RGBA image generators. It is not a second human "
            "validation and does not extend ATC or DASC to images."
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _format_report(summary: dict[str, Any]) -> str:
    primary = summary["protocols"][PRIMARY_PROTOCOL]
    native = summary["protocols"]["native"]
    lines = [
        "# TSA-v7 static RGBA cross-format transfer",
        "",
        "This audit applies the frozen video-validated TSA-v7 head to the 60 "
        "image prompts that preserve the same transparent-material or "
        "volumetric-effect semantic contracts. No image-model output or image "
        "human label is used to refit the metric.",
        "All reported TSA values use the unified public [0,1] range.",
        "",
        "## Primary result (canonical 512×512)",
        "",
        "| Model | TSA-v7 | Median | Prompt wins | Transparent material | Volumetric VFX |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        item = primary["by_model"][model]
        lines.append(
            f"| {DISPLAY_NAMES[model]} | {item['mean']:.3f} | "
            f"{item['median']:.3f} | "
            f"{primary['prompt_win_count'].get(model, 0):g}/60 | "
            f"{item['category']['transparent_material']['mean']:.3f} | "
            f"{item['category']['semi_transparent_volumetric_vfx']['mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Ranking: "
            + " > ".join(DISPLAY_NAMES[name] for name in primary["ranking"])
            + ".",
            "",
            "`LayerDiffuse (T2I, image-only)` is the native static RGBA "
            "generator. It is not the excluded LayerDiffuse+AnimateDiff "
            "(`LD+AD`) video pipeline.",
            "",
            "## Paired prompt differences",
            "",
            "| Difference | Mean | 95% paired bootstrap CI | Prompt wins (left–tie–right) |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, item in primary["pairwise"].items():
        low, high = item["paired_bootstrap_95"]
        lines.append(
            f"| {label} | {item['mean_difference']:.3f} | "
            f"[{low:.3f}, {high:.3f}] | "
            f"{item['left_win']}–{item['tie']}–{item['right_win']} |"
        )
    lines.extend(
        [
            "",
            "## Resolution sensitivity",
            "",
            "| Model | Native mean | Canonical mean | Shift | Per-prompt Spearman |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model in MODELS:
        item = summary["protocol_stability"][model]
        lines.append(
            f"| {DISPLAY_NAMES[model]} | {item['native_mean']:.3f} | "
            f"{item['canonical_512_mean']:.3f} | "
            f"{item['mean_shift_canonical_minus_native']:+.3f} | "
            f"{item['per_prompt_spearman']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Native-resolution ranking: "
            + " > ".join(DISPLAY_NAMES[name] for name in native["ranking"])
            + ".",
            "",
            "## Claim boundary",
            "",
            "This is a cross-format applicability experiment, not a second "
            "text-to-video leaderboard or a second human validation. TSA is "
            "frame-local and transfers; ATC and DASC require a temporal axis "
            "and are therefore intentionally excluded.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    rows = evaluate()
    summary = build_summary(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUTPUT_DIR / "per_image.csv", rows)
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "README.md").write_text(_format_report(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
