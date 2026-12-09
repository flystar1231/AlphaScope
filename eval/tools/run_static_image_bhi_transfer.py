#!/usr/bin/env python3
"""Evaluate formal BHI as a static transfer on existing RGBA images.

The human-aligned BHI construct is frame-local, so each PNG is evaluated as a
one-frame RGBA sequence. Boundary width is normalized to the 512 px reference
resolution to make 512 and 1024 px native outputs comparable without
resampling their edge colors.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metric import EVALUATOR_VERSION, METRIC_SPEC_VERSION
from metric.core.config import load_config
from metric.core.types import BenchmarkSample
from metric.metrics.alpha_lowlevel import compute_bhi


PROMPTS = ROOT / "prompt/rgba_image_transfer_v1.csv"
AUDIT_ID = "bhi_static_image_transfer_v1_23_20260726"
BHI_DEFINITION = "raw_rgba_local_composite_halo_v2"
OUTPUT_DIR = (
    ROOT
    / (
        "evaluations/"
        f"metric_spec_{METRIC_SPEC_VERSION.replace('.', '_')}/"
        f"evaluator_{EVALUATOR_VERSION.replace('.', '_')}/audits"
    )
    / AUDIT_ID
)
MODELS = {
    "LayerDiffuse": ROOT / "media/image/LayerDiffuse",
    "AlphaVAE": ROOT / "media/image/AlphaVAE",
    "OmniAlpha": ROOT / "media/image/OmniAlpha",
}
REFERENCE_MIN_DIMENSION = 512
REFERENCE_BOUNDARY_RADIUS = 2
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20_260_726


def _mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return float(np.mean(materialized)) if materialized else 0.0


def _read_prompts() -> list[dict[str, str]]:
    with PROMPTS.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row for row in rows if "BHI" in json.loads(row.get("intended_metrics") or "[]")
    ]
    if len(selected) != 60:
        raise ValueError(f"Expected 60 image BHI prompts, found {len(selected)}")
    return selected


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_result_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _paired_bootstrap_interval(
    differences: list[float],
    *,
    seed: int,
) -> list[float]:
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAP_REPLICATES, len(values)),
    )
    means = values[sampled].mean(axis=1)
    return [
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    ]


def _config_for_image(width: int, height: int):
    config = load_config(device="cpu")
    scale = min(width, height) / REFERENCE_MIN_DIMENSION
    thresholds = dict(config.thresholds)
    thresholds["bhi_boundary_radius_px"] = float(
        max(1, round(REFERENCE_BOUNDARY_RADIUS * scale))
    )
    return replace(config, thresholds=thresholds)


def evaluate_images() -> list[dict[str, Any]]:
    prompts = _read_prompts()
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="alphavbench_bhi_static_") as tmp:
        temp_root = Path(tmp)
        for model, model_root in MODELS.items():
            for prompt in prompts:
                prompt_id = prompt["prompt_id"]
                image_path = model_root / f"{prompt_id}.png"
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                with Image.open(image_path) as image:
                    if image.mode != "RGBA":
                        raise ValueError(f"Expected RGBA image: {image_path}")
                    width, height = image.size

                frames_dir = temp_root / model / prompt_id
                frames_dir.mkdir(parents=True)
                (frames_dir / "000000.png").symlink_to(image_path)
                config = _config_for_image(width, height)
                sample = BenchmarkSample(
                    prompt_id=prompt_id,
                    prompt=prompt["prompt"],
                    prompt_metadata=dict(prompt),
                    generation_metadata={
                        "media_type": "image",
                        "width": width,
                        "height": height,
                    },
                    model_name=model,
                    assets={"rgba_frames": frames_dir},
                    run_dir=model_root,
                )
                result = compute_bhi(sample, config)
                details = result.details or {}
                if (
                    result.status != "error"
                    and details.get("definition") != BHI_DEFINITION
                ):
                    raise RuntimeError(
                        f"{model}/{prompt_id} used unexpected BHI "
                        f"definition: {details.get('definition')!r}"
                    )
                frame_details = (
                    details.get("frames", [{}])[0] if details.get("frames") else {}
                )
                rows.append(
                    {
                        "metric_spec_version": METRIC_SPEC_VERSION,
                        "evaluator_version": EVALUATOR_VERSION,
                        "metric_definition": details.get("definition"),
                        "model": model,
                        "prompt_id": prompt_id,
                        "prompt": prompt["prompt"],
                        "category": prompt["category"],
                        "subcategory": prompt["subcategory"],
                        "width": width,
                        "height": height,
                        "normalized_boundary_radius_px": int(
                            config.thresholds["bhi_boundary_radius_px"]
                        ),
                        "status": result.status,
                        "bhi": "" if result.value is None else float(result.value),
                        "raw_error": details.get("raw_error"),
                        "affected_boundary_fraction": details.get(
                            "affected_boundary_fraction"
                        ),
                        "mean_composite_delta_before_jnd": frame_details.get(
                            "mean_composite_delta_before_jnd"
                        ),
                        "spatial_mean_error": frame_details.get("spatial_mean_error"),
                        "soft_boundary_area": frame_details.get("soft_boundary_area"),
                        "reference_coverage": details.get("mean_reference_coverage"),
                        "normal_reference_coverage": details.get(
                            "mean_normal_reference_coverage"
                        ),
                        "fallback_reference_coverage": details.get(
                            "mean_fallback_reference_coverage"
                        ),
                        "reference_pixel_count": frame_details.get(
                            "reference_pixel_count"
                        ),
                        "valid_frame_ratio": details.get("valid_frame_ratio"),
                        "error": result.error or "",
                    }
                )
    return rows


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, Any] = {}
    ok_sets: dict[str, set[str]] = {}
    for model in MODELS:
        model_rows = [row for row in rows if row["model"] == model]
        ok_rows = [row for row in model_rows if row["status"] == "ok"]
        values = [float(row["bhi"]) for row in ok_rows]
        ok_sets[model] = {str(row["prompt_id"]) for row in ok_rows}
        category_summary: dict[str, Any] = {}
        for category in sorted({str(row["category"]) for row in model_rows}):
            category_rows = [row for row in ok_rows if row["category"] == category]
            category_summary[category] = {
                "ok_count": len(category_rows),
                "routed_count": sum(row["category"] == category for row in model_rows),
                "conditional_mean": _mean(float(row["bhi"]) for row in category_rows),
            }
        by_model[model] = {
            "routed_count": len(model_rows),
            "ok_count": len(ok_rows),
            "skip_count": sum(row["status"] == "skipped" for row in model_rows),
            "error_count": sum(row["status"] == "error" for row in model_rows),
            "conditional_mean": _mean(values),
            "median": float(np.median(values)) if values else None,
            "q25": float(np.quantile(values, 0.25)) if values else None,
            "q75": float(np.quantile(values, 0.75)) if values else None,
            "category": category_summary,
            "status_counts": dict(Counter(str(row["status"]) for row in model_rows)),
        }

    common = set.intersection(*(ok_sets[model] for model in MODELS))
    common_means = {
        model: _mean(
            float(row["bhi"])
            for row in rows
            if row["model"] == model and row["prompt_id"] in common
        )
        for model in MODELS
    }
    values_by_model = {
        model: {
            str(row["prompt_id"]): float(row["bhi"])
            for row in rows
            if row["model"] == model and row["prompt_id"] in common
        }
        for model in MODELS
    }
    model_names = list(MODELS)
    pairwise: list[dict[str, Any]] = []
    pair_seed = BOOTSTRAP_SEED
    for left_index, left_model in enumerate(model_names):
        for right_model in model_names[left_index + 1 :]:
            differences = [
                values_by_model[left_model][prompt_id]
                - values_by_model[right_model][prompt_id]
                for prompt_id in sorted(common)
            ]
            pairwise.append(
                {
                    "left_model": left_model,
                    "right_model": right_model,
                    "prompt_count": len(differences),
                    "mean_difference": _mean(differences),
                    "paired_bootstrap_95": _paired_bootstrap_interval(
                        differences,
                        seed=pair_seed,
                    ),
                    "left_win": sum(value > 0.0 for value in differences),
                    "tie": sum(value == 0.0 for value in differences),
                    "right_win": sum(value < 0.0 for value in differences),
                }
            )
            pair_seed += 1
    common_category: dict[str, Any] = {}
    for category in sorted(
        {str(row["category"]) for row in rows if row["prompt_id"] in common}
    ):
        category_prompt_ids = {
            str(row["prompt_id"])
            for row in rows
            if row["prompt_id"] in common and row["category"] == category
        }
        common_category[category] = {
            "prompt_count": len(category_prompt_ids),
            "mean": {
                model: _mean(
                    float(row["bhi"])
                    for row in rows
                    if row["model"] == model and row["prompt_id"] in category_prompt_ids
                )
                for model in MODELS
            },
        }
    return {
        "audit_id": AUDIT_ID,
        "metric_spec_version": METRIC_SPEC_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "metric": "BHI",
        "public_score_range": [0.0, 1.0],
        "direction": "higher_is_better",
        "metric_definition": BHI_DEFINITION,
        "formal_bhi_human_alignment": {
            "agreement": 55,
            "comparable": 69,
            "rate": 55 / 69,
        },
        "formal_video_leaderboard": False,
        "cross_format_transfer": True,
        "construct": "frame_local_compositing_visible_boundary_contamination",
        "source_data": "existing three-model transparent-image outputs",
        "new_generation_required": False,
        "prompt_count": 60,
        "model_count": len(MODELS),
        "attempt_count": len(rows),
        "resolution_protocol": {
            "resampling": False,
            "reference_min_dimension": REFERENCE_MIN_DIMENSION,
            "reference_boundary_radius_px": REFERENCE_BOUNDARY_RADIUS,
            "rule": "round(2 * native_min_dimension / 512), minimum 1 px",
        },
        "bootstrap": {
            "unit": "prompt",
            "paired": True,
            "replicates": BOOTSTRAP_REPLICATES,
            "seed_base": BOOTSTRAP_SEED,
        },
        "by_model": by_model,
        "strict_common": {
            "prompt_count": len(common),
            "prompt_ids": sorted(common),
            "mean": common_means,
            "ranking": sorted(common_means, key=common_means.get, reverse=True),
            "category": common_category,
        },
        "strict_common_pairwise": pairwise,
        "paper_role": "frame_local_cross_format_transfer",
    }


def _image_url(model: str, prompt_id: str) -> str:
    return "/" + str((MODELS[model] / f"{prompt_id}.png").relative_to(ROOT))


def build_html(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    by_key = {(str(row["prompt_id"]), str(row["model"])): row for row in rows}
    prompt_rows: list[str] = []
    prompts = _read_prompts()
    for prompt in prompts:
        prompt_id = prompt["prompt_id"]
        cells: list[str] = []
        for model in MODELS:
            row = by_key[(prompt_id, model)]
            score = "skip" if row["bhi"] == "" else f"{float(row['bhi']):.3f}"
            cells.append(
                f"""<td><strong>{html.escape(model)}</strong> · BHI {score}<br>
<span class="split"><img loading="lazy" src="{_image_url(model, prompt_id)}"></span>
<small>{row["width"]}×{row["height"]}; boundary {row["normalized_boundary_radius_px"]} px; {html.escape(str(row["status"]))}</small></td>"""
            )
        prompt_rows.append(
            f"""<tr data-category="{html.escape(prompt["category"])}"><th>{html.escape(prompt_id)}<br><small>{html.escape(prompt["prompt"])}</small></th>{"".join(cells)}</tr>"""
        )

    summary_rows = []
    common_means = summary["strict_common"]["mean"]
    for model, model_summary in summary["by_model"].items():
        summary_rows.append(
            f"<tr><td>{html.escape(model)}</td><td>{model_summary['ok_count']}/60</td>"
            f"<td>{model_summary['conditional_mean']:.4f}</td>"
            f"<td>{common_means[model]:.4f}</td>"
            f"<td>{model_summary['median']:.4f}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BHI static image transfer audit</title>
<style>
body{{font-family:system-ui,sans-serif;margin:20px;background:#10131a;color:#edf1f7}} h1{{font-size:22px}} .note{{max-width:1150px;color:#bdc7d6;line-height:1.55}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin-bottom:24px}} th,td{{border:1px solid #394253;padding:8px;vertical-align:top}} th{{background:#202735}} small{{display:block;color:#aeb8c8;max-width:360px}}
.split{{display:block;width:260px;height:260px;margin:6px 0;background:linear-gradient(90deg,#111 0 50%,#eee 50% 100%);overflow:hidden}} .split img{{width:100%;height:100%;object-fit:contain}}
button{{margin:4px;padding:7px 12px}}
</style></head><body>
<h1>BHI 透明图像静态迁移审计</h1>
<p class="note">这里使用正式的人类偏好对齐 BHI 定义：从局部内法线方向寻找干净前景参考，并测量黑/白合成背景上的可见边界污染。页面将同一 RGBA 图显示在黑/白分屏背景上，便于观察暗边、亮边、色边和 halo。512 与 1024 输出不重采样，边界带按分辨率归一化。</p>
<table><thead><tr><th>模型</th><th>可评</th><th>条件均值</th><th>严格共同集均值</th><th>中位数</th></tr></thead><tbody>{"".join(summary_rows)}</tbody></table>
<div><button onclick="filterRows('all')">全部</button><button onclick="filterRows('opaque_object')">不透明对象</button><button onclick="filterRows('soft_edge_fine_structure')">细结构边缘</button></div>
<table><thead><tr><th>Prompt</th>{"".join(f"<th>{html.escape(model)}</th>" for model in MODELS)}</tr></thead><tbody>{"".join(prompt_rows)}</tbody></table>
<script>function filterRows(c){{document.querySelectorAll('tbody tr[data-category]').forEach(r=>r.style.display=(c==='all'||r.dataset.category===c)?'':'none')}};</script>
</body></html>"""


def build_readme(summary: dict[str, Any]) -> str:
    lines = [
        "# BHI static-image transfer under Metric Spec 1.23",
        "",
        f"Metric spec: `{METRIC_SPEC_VERSION}`. Evaluator: "
        f"`{EVALUATOR_VERSION}`. Definition: `{BHI_DEFINITION}`.",
        "",
        "This audit reuses the existing 60 BHI-routed RGBA images from each of",
        "LayerDiffuse, AlphaVAE, and OmniAlpha. No image or video was regenerated.",
        "The formal human-aligned BHI is frame-local, so the same local-reference",
        "compositing-visible contamination construct is evaluated on each PNG as",
        "a one-frame sequence.",
        "",
        "| Model | OK/routed | conditional mean | strict-common mean | median |",
        "|---|---:|---:|---:|---:|",
    ]
    common = summary["strict_common"]
    for model, row in summary["by_model"].items():
        lines.append(
            f"| {model} | {row['ok_count']}/{row['routed_count']} | "
            f"{row['conditional_mean']:.4f} | {common['mean'][model]:.4f} | "
            f"{row['median']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Strict common prompt count: `{common['prompt_count']}`. Ranking: "
            + " > ".join(common["ranking"])
            + ".",
            "",
            "| Pair | Mean BHI difference | Paired prompt-bootstrap 95% | Wins |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in summary["strict_common_pairwise"]:
        interval = row["paired_bootstrap_95"]
        lines.append(
            f"| {row['left_model']} − {row['right_model']} | "
            f"{row['mean_difference']:.4f} | "
            f"[{interval[0]:.4f}, {interval[1]:.4f}] | "
            f"{row['left_win']}/{row['tie']}/{row['right_win']} |"
        )
    lines.extend(
        [
            "",
            "Native 512/1024 outputs are not resampled. The two-pixel boundary",
            "radius at 512 px is scaled by native minimum dimension, preventing a",
            "fixed-pixel comparison from favoring one resolution.",
            "",
            "The metric definition is the same BHI that reaches 55/69 (79.7%)",
            "directional agreement in the completed human-preference experiment.",
            "`per_image.csv` contains all 180 attempts and `index.html` shows every",
            "image over a black/white split background.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-scores",
        action="store_true",
        help="Rebuild summary/README/HTML from the existing per_image.csv.",
    )
    args = parser.parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.reuse_scores:
        rows = _read_result_rows(OUTPUT_DIR / "per_image.csv")
    else:
        rows = evaluate_images()
    if len(rows) != 60 * len(MODELS):
        raise RuntimeError(f"Expected 180 BHI attempts, found {len(rows)}")
    errors = [row for row in rows if row["status"] == "error"]
    if errors:
        raise RuntimeError(f"Static BHI produced {len(errors)} errors")
    summary = build_summary(rows)
    if not args.reuse_scores:
        _write_csv(OUTPUT_DIR / "per_image.csv", rows)
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "README.md").write_text(build_readme(summary), encoding="utf-8")
    (OUTPUT_DIR / "index.html").write_text(build_html(rows, summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
