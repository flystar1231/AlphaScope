#!/usr/bin/env python3
"""Summarize static image transfer, test boundary halos and verify the TSA scoring head."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metric.core.config import load_config
from metric.metrics.alpha_boundary_quality import (
    _frame_bhi_local_composite,
    bhi_settings_from_config,
)
from metric.models.tsa_head import load_tsa_model


RESULTS = ROOT.parent / "results"
BHI_AUDIT = RESULTS / "static120/bhi"
TSA_AUDIT = RESULTS / "static120/tsa"
DEFAULT_OUTPUT = RESULTS / "diagnostics"

IMAGE_MODELS = ("LayerDiffuse", "AlphaVAE", "OmniAlpha")
FIGURE_PROMPTS = (
    ("rgba_image_full_0031", "Hair", "BHI"),
    ("rgba_image_full_0090", "Lens refraction", "TSA"),
    ("rgba_image_full_0093", "Smoke", "TSA"),
    ("rgba_image_full_0115", "Particles", "TSA"),
)
BHI_COLORS = {
    "warm_red": (0.80, 0.15, 0.08),
    "cool_cyan": (0.10, 0.65, 0.85),
    "warm_yellow": (0.80, 0.75, 0.15),
    "violet": (0.65, 0.20, 0.75),
}
BHI_MATTES = ("black", "white")
BHI_STRENGTHS = (0.0, 0.15, 0.30, 0.45, 0.60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return "" if not math.isfinite(number) else f"{number:.12g}"
    return str(value)


def _write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fields: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def build_static_tables() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bhi = _read_json(BHI_AUDIT / "summary.json")
    tsa = _read_json(TSA_AUDIT / "summary.json")
    tsa_primary = tsa["protocols"]["canonical_512"]

    summary_rows: list[dict[str, Any]] = []
    for model in IMAGE_MODELS:
        bhi_model = bhi["by_model"][model]
        tsa_model = tsa_primary["by_model"][model]
        summary_rows.append(
            {
                "model": model,
                "generator_format": "static_rgba_image",
                "generated_image_count": 150,
                "bhi_routed_count": bhi_model["routed_count"],
                "bhi_ok_count": bhi_model["ok_count"],
                "bhi_strict_common_prompt_count": bhi["strict_common"][
                    "prompt_count"
                ],
                "bhi_strict_common_mean": bhi["strict_common"]["mean"][model],
                "tsa_routed_count": tsa_model["count"],
                "tsa_protocol": "canonical_512",
                "tsa_mean": tsa_model["mean"],
                "tsa_frozen_head_refit_on_images": tsa[
                    "frozen_head_refit_on_images"
                ],
            }
        )

    pairwise_rows: list[dict[str, Any]] = []
    for row in bhi["strict_common_pairwise"]:
        low, high = row["paired_bootstrap_95"]
        pairwise_rows.append(
            {
                "metric": "BHI",
                "left_model": row["left_model"],
                "right_model": row["right_model"],
                "prompt_count": row["prompt_count"],
                "mean_difference": row["mean_difference"],
                "bootstrap_95_low": low,
                "bootstrap_95_high": high,
                "interpretation": (
                    "approximately_tied" if low <= 0.0 <= high else "resolved"
                ),
            }
        )
    for label, row in tsa_primary["pairwise"].items():
        left, right = label.split(" minus ", maxsplit=1)
        low, high = row["paired_bootstrap_95"]
        pairwise_rows.append(
            {
                "metric": "TSA",
                "left_model": left,
                "right_model": right,
                "prompt_count": row["prompt_count"],
                "mean_difference": row["mean_difference"],
                "bootstrap_95_low": low,
                "bootstrap_95_high": high,
                "interpretation": (
                    "approximately_tied" if low <= 0.0 <= high else "resolved"
                ),
            }
        )
    return summary_rows, pairwise_rows


def _checkerboard(size: tuple[int, int], tile: int = 20) -> Image.Image:
    width, height = size
    yy, xx = np.indices((height, width))
    cells = ((xx // tile + yy // tile) % 2).astype(np.uint8)
    values = np.where(cells[..., None] == 0, 205, 245).astype(np.uint8)
    rgb = np.repeat(values, 3, axis=-1)
    return Image.fromarray(rgb, mode="RGB").convert("RGBA")


def _inspection_cell(image: Image.Image, size: int) -> Image.Image:
    rgba = image.convert("RGBA").resize(
        (size, size),
        Image.Resampling.LANCZOS,
    )
    backgrounds = (
        Image.new("RGBA", (size, size), (0, 0, 0, 255)),
        Image.new("RGBA", (size, size), (255, 255, 255, 255)),
        _checkerboard((size, size)),
    )
    composites = [Image.alpha_composite(background, rgba) for background in backgrounds]
    cell = Image.new("RGB", (size, size), "white")
    bounds = (0, size // 3, 2 * size // 3, size)
    for index, composite in enumerate(composites):
        left, right = bounds[index], bounds[index + 1]
        crop = composite.convert("RGB").crop((left, 0, right, size))
        cell.paste(crop, (left, 0))
    draw = ImageDraw.Draw(cell)
    for x in bounds[1:-1]:
        draw.line((x, 0, x, size), fill=(90, 90, 90), width=1)
    return cell


def _load_static_case_scores() -> dict[tuple[str, str, str], float]:
    targets = {prompt_id for prompt_id, _, _ in FIGURE_PROMPTS}
    scores: dict[tuple[str, str, str], float] = {}
    with (BHI_AUDIT / "per_image.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        for row in csv.DictReader(handle):
            if (
                row["prompt_id"] in targets
                and row["model"] in IMAGE_MODELS
                and row["status"] == "ok"
            ):
                scores[("BHI", row["prompt_id"], row["model"])] = float(
                    row["bhi"]
                )
    with (TSA_AUDIT / "per_image.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        for row in csv.DictReader(handle):
            if (
                row["protocol"] == "canonical_512"
                and row["prompt_id"] in targets
                and row["model"] in IMAGE_MODELS
            ):
                scores[("TSA", row["prompt_id"], row["model"])] = float(
                    row["tsa"]
                )
    expected = {
        (metric, prompt_id, model)
        for prompt_id, _, metric in FIGURE_PROMPTS
        for model in IMAGE_MODELS
    }
    missing = sorted(expected - scores.keys())
    if missing:
        raise RuntimeError(f"Missing static-image case scores: {missing}")
    return scores


def build_static_figure(output_path: Path) -> None:
    cell_size = 400
    left_margin = 270
    header_height = 72
    score_strip = 38
    row_gap = score_strip + 8
    width = left_margin + len(IMAGE_MODELS) * cell_size
    height = header_height + len(FIGURE_PROMPTS) * (cell_size + row_gap)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    scores = _load_static_case_scores()
    regular = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        20,
    )
    bold = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        24,
    )
    small = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        17,
    )

    draw.text((10, 22), "Black | White | Checker", fill="black", font=small)
    for column, model in enumerate(IMAGE_MODELS):
        x = left_margin + column * cell_size
        label_box = draw.textbbox((0, 0), model, font=bold)
        label_width = label_box[2] - label_box[0]
        draw.text(
            (x + (cell_size - label_width) / 2, 18),
            model,
            fill="black",
            font=bold,
        )

    for row_index, (prompt_id, label, metric) in enumerate(FIGURE_PROMPTS):
        y = header_height + row_index * (cell_size + row_gap)
        draw.text((10, y + 18), label, fill="black", font=bold)
        draw.text((10, y + 54), f"{metric} case", fill=(35, 35, 35), font=regular)
        draw.text((10, y + 86), prompt_id, fill=(70, 70, 70), font=small)
        for column, model in enumerate(IMAGE_MODELS):
            source = ROOT / "media" / "image" / model / f"{prompt_id}.png"
            if not source.is_file():
                raise FileNotFoundError(source)
            with Image.open(source) as image:
                cell = _inspection_cell(image, cell_size)
            x = left_margin + column * cell_size
            canvas.paste(cell, (x, y))
            score_label = f"{metric} = {scores[(metric, prompt_id, model)]:.3f}"
            score_box = draw.textbbox((0, 0), score_label, font=regular)
            score_width = score_box[2] - score_box[0]
            draw.text(
                (
                    x + (cell_size - score_width) / 2,
                    y + cell_size + 7,
                ),
                score_label,
                fill=(35, 35, 35),
                font=regular,
            )
        draw.line(
            (0, y + cell_size + score_strip, width, y + cell_size + score_strip),
            fill=(220, 220, 220),
            width=1,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, optimize=True)


def _bhi_alpha_fixture(size: int = 256) -> np.ndarray:
    yy, xx = np.indices((size, size))
    radius = np.sqrt((xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2)
    return np.clip((80.0 - radius) / 6.0, 0.0, 1.0).astype(np.float32)


def _bhi_contaminated_rgb(
    alpha: np.ndarray,
    color_value: Sequence[float],
    matte: str,
    strength: float,
) -> np.ndarray:
    clean = np.empty((*alpha.shape, 3), dtype=np.float32)
    clean[...] = np.asarray(color_value, dtype=np.float32)
    if matte == "black":
        return clean * (1.0 - strength * (1.0 - alpha[..., None]))
    if matte == "white":
        return clean + strength * (1.0 - alpha[..., None]) * (1.0 - clean)
    raise ValueError(f"Unknown matte: {matte}")


def build_bhi_monotonicity() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    config = load_config(device="cpu")
    settings = bhi_settings_from_config(config)
    alpha = _bhi_alpha_fixture()
    detail_rows: list[dict[str, Any]] = []
    fixture_scores: dict[str, list[float]] = {}

    for color_name, color_value in BHI_COLORS.items():
        for matte in BHI_MATTES:
            fixture = f"{color_name}_{matte}_matte"
            scores: list[float] = []
            for severity, strength in enumerate(BHI_STRENGTHS):
                rgb = _bhi_contaminated_rgb(
                    alpha,
                    color_value,
                    matte,
                    strength,
                )
                diagnostic = _frame_bhi_local_composite(
                    rgb,
                    alpha,
                    config,
                    settings,
                )
                if not diagnostic["evaluable"]:
                    raise RuntimeError(f"BHI synthetic fixture is not evaluable: {fixture}")
                raw_error = float(diagnostic["spatial_event_error"])
                score = float(2.0 ** (-raw_error / settings.score_half_error))
                scores.append(score)
                detail_rows.append(
                    {
                        "fixture": fixture,
                        "matte": matte,
                        "color": color_name,
                        "severity": severity,
                        "contamination_strength": strength,
                        "bhi": score,
                        "raw_error": raw_error,
                        "mean_composite_delta_before_jnd": diagnostic[
                            "mean_composite_delta_before_jnd"
                        ],
                        "reference_pixel_count": diagnostic[
                            "reference_pixel_count"
                        ],
                    }
                )
            fixture_scores[fixture] = scores

    summary_rows: list[dict[str, Any]] = []
    for severity, strength in enumerate(BHI_STRENGTHS):
        values = np.asarray(
            [scores[severity] for scores in fixture_scores.values()],
            dtype=np.float64,
        )
        summary_rows.append(
            {
                "severity": severity,
                "contamination_strength": strength,
                "fixture_count": len(values),
                "mean_bhi": values.mean(),
                "minimum_bhi": values.min(),
                "maximum_bhi": values.max(),
            }
        )

    strictly_decreasing = {
        fixture: all(
            scores[index] > scores[index + 1]
            for index in range(len(scores) - 1)
        )
        for fixture, scores in fixture_scores.items()
    }
    mean_scores = [float(row["mean_bhi"]) for row in summary_rows]
    summary = {
        "definition": "raw_rgba_local_composite_halo",
        "fixture_count": len(fixture_scores),
        "severity_levels": len(BHI_STRENGTHS),
        "contamination_strengths": list(BHI_STRENGTHS),
        "fixture_resolution": [256, 256],
        "soft_circle_radius_px": 80,
        "soft_edge_width_px": 6,
        "all_fixtures_strictly_decreasing": all(strictly_decreasing.values()),
        "strictly_decreasing_by_fixture": strictly_decreasing,
        "spearman_severity_vs_mean_bhi": float(
            spearmanr(range(len(mean_scores)), mean_scores).statistic
        ),
        "mean_bhi_by_severity": mean_scores,
        "pass": (
            all(strictly_decreasing.values())
            and math.isclose(
                float(spearmanr(range(len(mean_scores)), mean_scores).statistic),
                -1.0,
                abs_tol=1e-12,
            )
        ),
    }
    return detail_rows, summary_rows, summary


def build_bhi_figure(
    output_path: Path,
    detail_rows: Sequence[dict[str, Any]],
) -> None:
    cell_size = 230
    left_margin = 275
    header_height = 82
    score_strip = 42
    row_gap = 14
    width = left_margin + len(BHI_STRENGTHS) * cell_size
    height = header_height + 2 * (cell_size + score_strip + row_gap)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    regular = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        19,
    )
    bold = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        22,
    )
    small = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        17,
    )
    alpha = _bhi_alpha_fixture()
    score_by_setting = {
        (str(row["matte"]), float(row["contamination_strength"])): float(
            row["bhi"]
        )
        for row in detail_rows
        if row["color"] == "warm_red"
    }

    draw.text((10, 20), "Halo boundary zoom", fill="black", font=bold)
    for column, strength in enumerate(BHI_STRENGTHS):
        label = f"strength = {strength:.2f}"
        box = draw.textbbox((0, 0), label, font=small)
        label_width = box[2] - box[0]
        x = left_margin + column * cell_size
        draw.text(
            (x + (cell_size - label_width) / 2, 25),
            label,
            fill=(40, 40, 40),
            font=small,
        )

    row_specs = (
        ("black", "Black-matte halo\non white"),
        ("white", "White-matte halo\non black"),
    )
    for row_index, (matte, row_label) in enumerate(row_specs):
        y = header_height + row_index * (cell_size + score_strip + row_gap)
        draw.multiline_text(
            (10, y + 70),
            row_label,
            fill="black",
            font=bold,
            spacing=8,
        )
        background_color = (255, 255, 255, 255) if matte == "black" else (
            0,
            0,
            0,
            255,
        )
        for column, strength in enumerate(BHI_STRENGTHS):
            rgb = _bhi_contaminated_rgb(
                alpha,
                BHI_COLORS["warm_red"],
                matte,
                strength,
            )
            rgba_array = np.concatenate(
                [rgb, alpha[..., None]],
                axis=-1,
            )
            rgba_u8 = np.rint(np.clip(rgba_array, 0.0, 1.0) * 255.0).astype(
                np.uint8
            )
            foreground = Image.fromarray(rgba_u8, mode="RGBA")
            background = Image.new("RGBA", foreground.size, background_color)
            composite = Image.alpha_composite(background, foreground).convert(
                "RGB"
            )
            composite = composite.crop((170, 90, 246, 166)).resize(
                (cell_size, cell_size),
                Image.Resampling.LANCZOS,
            )
            x = left_margin + column * cell_size
            canvas.paste(composite, (x, y))
            draw.rectangle(
                (x, y, x + cell_size - 1, y + cell_size - 1),
                outline=(120, 120, 120),
                width=1,
            )
            score = score_by_setting[(matte, strength)]
            score_label = f"BHI = {score:.3f}"
            box = draw.textbbox((0, 0), score_label, font=regular)
            score_width = box[2] - box[0]
            draw.text(
                (
                    x + (cell_size - score_width) / 2,
                    y + cell_size + 7,
                ),
                score_label,
                fill=(35, 35, 35),
                font=regular,
            )
        draw.line(
            (
                0,
                y + cell_size + score_strip,
                width,
                y + cell_size + score_strip,
            ),
            fill=(220, 220, 220),
            width=1,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, optimize=True)


def _sigmoid(value: float) -> float:
    clipped = max(-40.0, min(40.0, float(value)))
    return 1.0 / (1.0 + math.exp(-clipped))


def build_tsa_analytic_checks() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model, payload = load_tsa_model()
    mean = np.asarray(model.mean, dtype=np.float64)
    scale = np.asarray(model.scale, dtype=np.float64)
    weights = np.asarray(model.weights, dtype=np.float64)
    rows: list[dict[str, Any]] = []

    centroid_latent = model.latent_score(mean)
    centroid_score = _sigmoid(centroid_latent)
    maximum_latent_error = 0.0
    maximum_pair_complement_error = 0.0
    direction_checks: list[bool] = []
    for index, feature in enumerate(model.feature_names):
        plus = mean.copy()
        minus = mean.copy()
        plus[index] += scale[index]
        minus[index] -= scale[index]
        plus_latent = model.latent_score(plus)
        minus_latent = model.latent_score(minus)
        expected_plus = float(weights[index])
        expected_minus = -float(weights[index])
        latent_error = max(
            abs(plus_latent - expected_plus),
            abs(minus_latent - expected_minus),
        )
        maximum_latent_error = max(maximum_latent_error, latent_error)
        pair_forward = model.pair_probability(plus, minus)
        pair_reverse = model.pair_probability(minus, plus)
        complement_error = abs(pair_forward + pair_reverse - 1.0)
        maximum_pair_complement_error = max(
            maximum_pair_complement_error,
            complement_error,
        )
        plus_score = _sigmoid(plus_latent)
        minus_score = _sigmoid(minus_latent)
        direction_ok = (
            plus_score > centroid_score > minus_score
            if weights[index] > 0.0
            else plus_score < centroid_score < minus_score
        )
        direction_checks.append(direction_ok)
        rows.append(
            {
                "feature": feature,
                "standardized_weight": weights[index],
                "plus_one_scale_latent": plus_latent,
                "expected_plus_latent": expected_plus,
                "minus_one_scale_latent": minus_latent,
                "expected_minus_latent": expected_minus,
                "plus_one_scale_score": plus_score,
                "minus_one_scale_score": minus_score,
                "pair_forward_probability": pair_forward,
                "pair_reverse_probability": pair_reverse,
                "direction_matches_weight": direction_ok,
            }
        )

    checks = {
        "feature_count_is_13": len(model.feature_names) == 13,
        "feature_schema_matches_artifact": tuple(payload["feature_names"])
        == model.feature_names,
        "all_scales_positive": bool(np.all(scale > 0.0)),
        "training_centroid_latent_is_zero": abs(centroid_latent) <= 1e-12,
        "training_centroid_score_is_half": abs(centroid_score - 0.5) <= 1e-12,
        "one_scale_latent_matches_weight": maximum_latent_error <= 1e-12,
        "pair_probability_is_antisymmetric": maximum_pair_complement_error <= 1e-12,
        "feature_direction_matches_weight": all(direction_checks),
    }
    summary = {
        "tsa_version": payload["tsa_version"],
        "formal_model_id": payload["formal_model_id"],
        "score_mapping": "sigmoid(((x - mean) / scale) @ weights)",
        "centroid_latent": centroid_latent,
        "centroid_score": centroid_score,
        "maximum_latent_formula_error": maximum_latent_error,
        "maximum_pair_complement_error": maximum_pair_complement_error,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    return rows, summary


def build_readme(
    static_rows: Sequence[dict[str, Any]],
    static_pairs: Sequence[dict[str, Any]],
    bhi_summary: dict[str, Any],
    tsa_summary: dict[str, Any],
) -> str:
    lines = [
        "# Static transfer and metric checks", "",
        "BHI uses the 59 prompts with valid scores from all three image generators. "
        "TSA uses 60 prompts with a fixed 512-pixel evaluation size.", "",
        "| Image generator | BHI | TSA |", "| :--- | ---: | ---: |",
    ]
    for row in static_rows:
        lines.append(f"| {row['model']} | {float(row['bhi_strict_common_mean']):.4f} | "
                     f"{float(row['tsa_mean']):.4f} |")
    lines.extend(["", "## Paired comparisons", "",
                  "| Metric | Pair | Mean difference | 95% interval |",
                  "| :--- | :--- | ---: | :--- |"])
    for row in static_pairs:
        lines.append(f"| {row['metric']} | {row['left_model']} vs. {row['right_model']} | "
                     f"{float(row['mean_difference']):.4f} | "
                     f"[{float(row['bootstrap_95_low']):.4f}, {float(row['bootstrap_95_high']):.4f}] |")
    lines.extend([
        "", "## Controlled checks", "",
        f"BHI was evaluated on {bhi_summary['fixture_count']} fixtures at "
        f"{bhi_summary['severity_levels']} halo levels. Mean Spearman correlation "
        f"with contamination was {float(bhi_summary['spearman_severity_vs_mean_bhi']):.2f}.",
        "", f"The maximum TSA linear-score reconstruction error was "
        f"{float(tsa_summary['maximum_latent_formula_error']):.2e}.",
        "", "![Static transfer examples](static_transfer_qualitative.png)",
        "", "![Increasing boundary halo contamination](bhi_halo_progression.png)",
    ])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    static_rows, static_pairs = build_static_tables()
    build_static_figure(output_dir / "static_transfer_qualitative.png")
    bhi_rows, bhi_aggregate, bhi_summary = build_bhi_monotonicity()
    build_bhi_figure(
        output_dir / "bhi_halo_progression.png",
        bhi_rows,
    )
    tsa_rows, tsa_summary = build_tsa_analytic_checks()

    _write_csv(
        output_dir / "static_transfer_summary.csv",
        static_rows,
        (
            "model",
            "generator_format",
            "generated_image_count",
            "bhi_routed_count",
            "bhi_ok_count",
            "bhi_strict_common_prompt_count",
            "bhi_strict_common_mean",
            "tsa_routed_count",
            "tsa_protocol",
            "tsa_mean",
            "tsa_frozen_head_refit_on_images",
        ),
    )
    _write_csv(
        output_dir / "static_transfer_pairwise.csv",
        static_pairs,
        (
            "metric",
            "left_model",
            "right_model",
            "prompt_count",
            "mean_difference",
            "bootstrap_95_low",
            "bootstrap_95_high",
            "interpretation",
        ),
    )
    _write_csv(
        output_dir / "bhi_halo_monotonicity.csv",
        bhi_rows,
        (
            "fixture",
            "matte",
            "color",
            "severity",
            "contamination_strength",
            "bhi",
            "raw_error",
            "mean_composite_delta_before_jnd",
            "reference_pixel_count",
        ),
    )
    _write_csv(
        output_dir / "bhi_halo_summary.csv",
        bhi_aggregate,
        (
            "severity",
            "contamination_strength",
            "fixture_count",
            "mean_bhi",
            "minimum_bhi",
            "maximum_bhi",
        ),
    )
    _write_csv(
        output_dir / "tsa_analytic_checks.csv",
        tsa_rows,
        (
            "feature",
            "standardized_weight",
            "plus_one_scale_latent",
            "expected_plus_latent",
            "minus_one_scale_latent",
            "expected_minus_latent",
            "plus_one_scale_score",
            "minus_one_scale_score",
            "pair_forward_probability",
            "pair_reverse_probability",
            "direction_matches_weight",
        ),
    )
    summary = {
        "schema_version": "metric_checks",
        "included_experiments": ["static_transfer", "controlled_checks"],
        "static_transfer": {
            "new_metric_evaluation": False,
            "new_generation": False,
            "image_generator_count": 3,
            "generated_images_per_model": 150,
            "quantitative_prompts_per_model": 120,
            "metrics": ["BHI", "TSA"],
            "tsa_protocol": "canonical_512",
            "tsa_frozen_head_refit_on_images": False,
            "qualitative_prompt_ids": [
                prompt_id for prompt_id, _, _ in FIGURE_PROMPTS
            ],
        },
        "controlled_checks": {
            "bhi_halo_monotonicity": bhi_summary,
            "tsa_analytic_formula": tsa_summary,
            "full_cross_sensitivity_matrix_run": False,
            "all_checks_pass": bool(
                bhi_summary["pass"] and tsa_summary["all_checks_pass"]
            ),
        },
        "files": [
            "metric_checks.md",
            "static_transfer_summary.csv",
            "static_transfer_pairwise.csv",
            "static_transfer_qualitative.png",
            "bhi_halo_monotonicity.csv",
            "bhi_halo_summary.csv",
            "bhi_halo_progression.png",
            "tsa_analytic_checks.csv",
            "metric_checks.json",
        ],
    }
    _write_json(output_dir / "metric_checks.json", summary)
    (output_dir / "metric_checks.md").write_text(
        build_readme(static_rows, static_pairs, bhi_summary, tsa_summary),
        encoding="utf-8",
    )
    print(f"output_dir={output_dir}")
    print(f"static_rows={len(static_rows)}")
    print(
        "bhi_monotonic="
        f"{bhi_summary['all_fixtures_strictly_decreasing']}"
    )
    print(f"tsa_all_checks_pass={tsa_summary['all_checks_pass']}")
    return 0 if summary["controlled_checks"]["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
