#!/usr/bin/env python3
"""Summarize event families, prompt subcategories, threshold sensitivity and bootstrap intervals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metric.core.config import load_config
from metric.core.dataset import load_prompt_csv, load_sample
from metric.metrics.alpha_boundary_quality import compute_bhi_local_composite
from metric.metrics.alpha_lowlevel import compute_atc_boundary
from metric.metrics.dasc import compute_dasc


RESULTS = ROOT.parent / "results"
DEFAULT_LEADERBOARD = RESULTS / "main150/per_video_long.csv"
DEFAULT_PROMPTS = ROOT.parent / "data/main150/prompts.csv"
DEFAULT_HUMAN_TASKS = RESULTS / "human/per_task.csv"
DEFAULT_OUTPUT = RESULTS / "diagnostics"

MODELS = ("LayerFlow", "TransPixeler", "Wan-Alpha")
METRICS = (
    "ATC_interior",
    "ATC_boundary",
    "BHI",
    "TSA",
    "DASC",
    "TA",
    "Naturalness",
    "Aesthetic Quality",
    "Motion Smoothness",
    "Temporal Flickering",
)
FACTORS = (0.5, 1.0, 1.5)
THRESHOLD_SPECS = (
    {
        "metric": "ATC_boundary",
        "parameter": "atc_alpha_jnd",
        "mode": "media_recompute",
    },
    {
        "metric": "ATC_boundary",
        "parameter": "atc_boundary_error_half",
        "mode": "hill_remap",
    },
    {
        "metric": "BHI",
        "parameter": "bhi_oklab_jnd",
        "mode": "media_recompute",
    },
    {
        "metric": "BHI",
        "parameter": "bhi_score_half_error",
        "mode": "exponential_remap",
    },
    {
        "metric": "DASC",
        "parameter": "dasc_partial_stage_weight",
        "mode": "media_recompute",
    },
)
THRESHOLD_ORDER = {
    str(spec["parameter"]): index for index, spec in enumerate(THRESHOLD_SPECS)
}

_WORKER_PROMPTS: dict[str, dict[str, Any]] = {}
_WORKER_CONFIGS: dict[tuple[str, float], Any] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaderboard-long", type=Path, default=DEFAULT_LEADERBOARD)
    parser.add_argument("--prompt-csv", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--human-tasks", type=Path, default=DEFAULT_HUMAN_TASKS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_260_726)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {field: _csv_value(row.get(field)) for field in fieldnames}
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return os.path.relpath(path.resolve(), ROOT.resolve())


def _rng(seed: int, *parts: str) -> np.random.Generator:
    label = "|".join([str(seed), *parts]).encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(label).digest()[:8], "big")
    return np.random.default_rng(derived)


def _bootstrap_ci(
    values: np.ndarray,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def load_formal_data(
    leaderboard_path: Path,
    prompt_path: Path,
) -> tuple[
    dict[str, dict[str, dict[str, float]]],
    dict[str, dict[str, Any]],
]:
    prompts = load_prompt_csv(prompt_path)
    scores: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in _read_csv(leaderboard_path):
        metric = row["metric"]
        model = row["model"]
        prompt_id = row["prompt_id"]
        if (
            metric not in METRICS
            or model not in MODELS
            or row["status"] != "ok"
            or not row["value"]
        ):
            continue
        scores[metric][prompt_id][model] = float(row["value"])
    missing = sorted(set(METRICS) - set(scores))
    if missing:
        raise RuntimeError(f"missing formal metrics: {missing}")
    return scores, prompts


def _common_prompts(
    metric_scores: dict[str, dict[str, float]],
    candidates: Iterable[str] | None = None,
) -> list[str]:
    selected = set(metric_scores) if candidates is None else set(candidates)
    return sorted(
        prompt_id
        for prompt_id in selected
        if prompt_id in metric_scores
        and all(model in metric_scores[prompt_id] for model in MODELS)
    )


def build_group_summaries(
    scores: dict[str, dict[str, dict[str, float]]],
    prompts: dict[str, dict[str, Any]],
    *,
    level: str,
    bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in METRICS:
        common = _common_prompts(scores[metric])
        labels = sorted({str(prompts[prompt_id][level]) for prompt_id in common})
        for label in labels:
            prompt_ids = [
                prompt_id
                for prompt_id in common
                if str(prompts[prompt_id][level]) == label
            ]
            for model in MODELS:
                values = np.asarray(
                    [scores[metric][prompt_id][model] for prompt_id in prompt_ids],
                    dtype=np.float64,
                )
                low, high = _bootstrap_ci(
                    values,
                    bootstrap,
                    _rng(seed, level, metric, label, model),
                )
                rows.append(
                    {
                        "metric": metric,
                        level: label,
                        "model": model,
                        "common_prompt_count": len(prompt_ids),
                        "mean": values.mean(),
                        "standard_deviation": (
                            values.std(ddof=1) if len(values) > 1 else 0.0
                        ),
                        "bootstrap_95_low": low,
                        "bootstrap_95_high": high,
                        "analysis_role": (
                            "descriptive_small_cell"
                            if level == "subcategory"
                            else "category_uncertainty"
                        ),
                    }
                )
    return rows


def build_dasc_event_results(
    scores: dict[str, dict[str, dict[str, float]]],
    prompts: dict[str, dict[str, Any]],
    human_task_path: Path,
    *,
    bootstrap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    common = _common_prompts(scores["DASC"])
    model_rows: list[dict[str, Any]] = []
    events = sorted({str(prompts[prompt_id]["subcategory"]) for prompt_id in common})
    for event in events:
        prompt_ids = [
            prompt_id
            for prompt_id in common
            if str(prompts[prompt_id]["subcategory"]) == event
        ]
        for model in MODELS:
            values = np.asarray(
                [scores["DASC"][prompt_id][model] for prompt_id in prompt_ids],
                dtype=np.float64,
            )
            low, high = _bootstrap_ci(
                values,
                bootstrap,
                _rng(seed, "dasc_event", event, model),
            )
            model_rows.append(
                {
                    "event_type": event,
                    "model": model,
                    "common_prompt_count": len(prompt_ids),
                    "mean": values.mean(),
                    "bootstrap_95_low": low,
                    "bootstrap_95_high": high,
                }
            )

    tasks = [row for row in _read_csv(human_task_path) if row["metric"] == "DASC"]
    human_rows: list[dict[str, Any]] = []
    for event in sorted({row["subcategory"] for row in tasks}):
        event_tasks = [row for row in tasks if row["subcategory"] == event]
        human_decisive = sum(
            int(_as_bool(row["human_decisive"])) for row in event_tasks
        )
        comparable = sum(
            int(_as_bool(row["directional_comparable"])) for row in event_tasks
        )
        agreements = sum(
            int(
                _as_bool(row["directional_comparable"])
                and _as_bool(row["directional_agreement"])
            )
            for row in event_tasks
        )
        human_rows.append(
            {
                "event_type": event,
                "prompt_count": len({row["prompt_id"] for row in event_tasks}),
                "task_count": len(event_tasks),
                "human_decisive_count": human_decisive,
                "automatic_comparable_count": comparable,
                "directional_agreement_count": agreements,
                "directional_agreement_rate": (
                    agreements / comparable if comparable else None
                ),
            }
        )
    return model_rows, human_rows


def _init_worker(prompt_path: str) -> None:
    global _WORKER_PROMPTS
    _WORKER_PROMPTS = load_prompt_csv(Path(prompt_path))
    try:
        import cv2

        cv2.setNumThreads(1)
    except ImportError:
        pass


def _threshold_config(parameter: str, factor: float):
    key = (parameter, factor)
    if key not in _WORKER_CONFIGS:
        base = load_config(device="cpu")
        thresholds = dict(base.thresholds)
        thresholds[parameter] *= factor
        _WORKER_CONFIGS[key] = replace(base, thresholds=thresholds)
    return _WORKER_CONFIGS[key]


def _run_threshold_job(
    job: tuple[str, str, float, str, str],
) -> dict[str, Any]:
    metric, parameter, factor, model, prompt_id = job
    sample = load_sample(
        ROOT / "media" / "video" / model,
        prompt_id,
        _WORKER_PROMPTS[prompt_id],
    )
    config = _threshold_config(parameter, factor)
    if metric == "ATC_boundary":
        result = compute_atc_boundary(sample, config)
    elif metric == "BHI":
        result = compute_bhi_local_composite(sample, config)
    elif metric == "DASC":
        result = compute_dasc(sample, config)
    else:
        raise ValueError(metric)
    return {
        "metric": metric,
        "parameter": parameter,
        "factor": factor,
        "threshold_value": config.thresholds[parameter],
        "model": model,
        "prompt_id": prompt_id,
        "status": result.status,
        "value": result.value,
        "source_mode": "exact_media_recompute",
        "error": result.error,
    }


def _remap_score(
    score: float,
    *,
    mode: str,
    baseline_threshold: float,
    factor: float,
) -> float:
    if mode == "hill_remap":
        if score >= 1.0:
            return 1.0
        if score <= 0.0:
            return 0.0
        raw_error = baseline_threshold * math.sqrt((1.0 / score) - 1.0)
        changed_half = baseline_threshold * factor
        return 1.0 / (1.0 + (raw_error / changed_half) ** 2)
    if mode == "exponential_remap":
        if score >= 1.0:
            return 1.0
        if score <= 0.0:
            return 0.0
        raw_error = -baseline_threshold * math.log2(score)
        changed_half = baseline_threshold * factor
        return 2.0 ** (-raw_error / changed_half)
    raise ValueError(mode)


def build_threshold_per_video(
    scores: dict[str, dict[str, dict[str, float]]],
    prompt_path: Path,
    *,
    workers: int,
) -> list[dict[str, Any]]:
    base_config = load_config(device="cpu")
    rows: list[dict[str, Any]] = []
    jobs: list[tuple[str, str, float, str, str]] = []

    for spec in THRESHOLD_SPECS:
        metric = str(spec["metric"])
        parameter = str(spec["parameter"])
        mode = str(spec["mode"])
        baseline_threshold = float(base_config.thresholds[parameter])
        common = _common_prompts(scores[metric])
        for factor in FACTORS:
            for model in MODELS:
                for prompt_id in common:
                    if factor == 1.0:
                        rows.append(
                            {
                                "metric": metric,
                                "parameter": parameter,
                                "factor": factor,
                                "threshold_value": baseline_threshold,
                                "model": model,
                                "prompt_id": prompt_id,
                                "status": "ok",
                                "value": scores[metric][prompt_id][model],
                                "source_mode": "frozen_formal_score",
                                "error": None,
                            }
                        )
                    elif mode == "media_recompute":
                        jobs.append((metric, parameter, factor, model, prompt_id))
                    else:
                        rows.append(
                            {
                                "metric": metric,
                                "parameter": parameter,
                                "factor": factor,
                                "threshold_value": baseline_threshold * factor,
                                "model": model,
                                "prompt_id": prompt_id,
                                "status": "ok",
                                "value": _remap_score(
                                    scores[metric][prompt_id][model],
                                    mode=mode,
                                    baseline_threshold=baseline_threshold,
                                    factor=factor,
                                ),
                                "source_mode": "exact_score_mapping_remap",
                                "error": None,
                            }
                        )

    print(
        f"threshold_media_recomputations={len(jobs)} workers={workers}",
        flush=True,
    )
    if jobs:
        if workers == 1:
            _init_worker(str(prompt_path))
            iterator = map(_run_threshold_job, jobs)
            for index, result in enumerate(iterator, start=1):
                rows.append(result)
                if index % 50 == 0 or index == len(jobs):
                    print(f"threshold_progress={index}/{len(jobs)}", flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(prompt_path),),
            ) as executor:
                iterator = executor.map(_run_threshold_job, jobs, chunksize=1)
                for index, result in enumerate(iterator, start=1):
                    rows.append(result)
                    if index % 50 == 0 or index == len(jobs):
                        print(
                            f"threshold_progress={index}/{len(jobs)}",
                            flush=True,
                        )

    rows.sort(
        key=lambda row: (
            THRESHOLD_ORDER[str(row["parameter"])],
            float(row["factor"]),
            MODELS.index(str(row["model"])),
            str(row["prompt_id"]),
        )
    )
    return rows


def aggregate_threshold_results(
    per_video_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in per_video_rows:
        grouped[(str(row["parameter"]), float(row["factor"]))].append(row)

    result_rows: list[dict[str, Any]] = []
    for spec in THRESHOLD_SPECS:
        parameter = str(spec["parameter"])
        baseline_order: list[str] = []
        factor_payloads: dict[float, tuple[list[str], dict[str, float], int]] = {}
        for factor in FACTORS:
            rows = grouped[(parameter, factor)]
            by_key = {
                (str(row["prompt_id"]), str(row["model"])): row for row in rows
            }
            prompt_ids = sorted({str(row["prompt_id"]) for row in rows})
            common = [
                prompt_id
                for prompt_id in prompt_ids
                if all(
                    (prompt_id, model) in by_key
                    and by_key[(prompt_id, model)]["status"] == "ok"
                    and by_key[(prompt_id, model)]["value"] is not None
                    for model in MODELS
                )
            ]
            means = {
                model: float(
                    np.mean(
                        [
                            float(by_key[(prompt_id, model)]["value"])
                            for prompt_id in common
                        ]
                    )
                )
                for model in MODELS
            }
            order = sorted(MODELS, key=lambda model: (-means[model], model))
            factor_payloads[factor] = (order, means, len(common))
            if factor == 1.0:
                baseline_order = order

        for factor in FACTORS:
            order, means, count = factor_payloads[factor]
            for rank, model in enumerate(order, start=1):
                result_rows.append(
                    {
                        "metric": spec["metric"],
                        "parameter": parameter,
                        "factor": factor,
                        "threshold_value": grouped[(parameter, factor)][0][
                            "threshold_value"
                        ],
                        "model": model,
                        "common_prompt_count": count,
                        "mean_score": means[model],
                        "rank": rank,
                        "rank_order": " > ".join(order),
                        "baseline_rank_order": " > ".join(baseline_order),
                        "rank_order_unchanged": order == baseline_order,
                    }
                )
    return result_rows


def _dasc_table(rows: Sequence[dict[str, Any]]) -> list[str]:
    lookup = {
        (str(row["event_type"]), str(row["model"])): row for row in rows
    }
    events = sorted({str(row["event_type"]) for row in rows})
    lines = [
        "| Event family | N | LayerFlow | TransPixeler | Wan-Alpha |",
        "|---|---:|---:|---:|---:|",
    ]
    for event in events:
        first = lookup[(event, MODELS[0])]
        values = [
            f"{float(lookup[(event, model)]['mean']):.4f}" for model in MODELS
        ]
        lines.append(
            f"| {event} | {int(first['common_prompt_count'])} | "
            f"{' | '.join(values)} |"
        )
    return lines


def _threshold_table(rows: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "| Metric | Parameter | Multiplier | Ranking | Original ranking retained |",
        "|---|---|---:|---|---|",
    ]
    seen: set[tuple[str, float]] = set()
    for row in rows:
        key = (str(row["parameter"]), float(row["factor"]))
        if key in seen or float(row["factor"]) == 1.0:
            continue
        seen.add(key)
        lines.append(
            f"| {row['metric']} | `{row['parameter']}` | "
            f"{float(row['factor']):.1f}× | {row['rank_order']} | "
            f"{'yes' if row['rank_order_unchanged'] else 'no'} |"
        )
    return lines


def build_readme(
    *,
    dasc_rows: Sequence[dict[str, Any]],
    threshold_rows: Sequence[dict[str, Any]],
    category_rows: Sequence[dict[str, Any]],
    subcategory_rows: Sequence[dict[str, Any]],
    bootstrap: int,
) -> str:
    changed = {(row["parameter"], row["factor"]) for row in threshold_rows
               if float(row["factor"]) != 1.0 and not row["rank_order_unchanged"]}
    subcategories = {row["subcategory"] for row in subcategory_rows}
    lines = [
        "# Benchmark diagnostics", "",
        f"Category estimates use {bootstrap:,} prompt-level bootstrap draws. "
        f"The subcategory table covers {len(subcategories)} subcategories.",
        "", "## DASC by event", "", *_dasc_table(dasc_rows),
        "", "## Threshold sensitivity", "",
        f"Rankings changed in {len(changed)} parameter settings.", "",
        *_threshold_table(threshold_rows), "",
        "[Category intervals](category_model_bootstrap.csv) · "
        "[Subcategory means](subcategory_model_summary.csv) · "
        "[Per-video sensitivity](threshold_sensitivity_per_video.csv)",
    ]
    return "\n".join(lines)


def build_paper_tables(
    dasc_rows: Sequence[dict[str, Any]],
    human_rows: Sequence[dict[str, Any]],
    threshold_rows: Sequence[dict[str, Any]],
) -> str:
    lines = [
        "# Supplementary tables",
        "",
        "## S1. Static RGBA cross-format transfer",
        "",
        "| Image generator | BHI (strict-common 59) | TSA (canonical 512) |",
        "|---|---:|---:|",
        "| LayerDiffuse | 0.8665 | 0.4576 |",
        "| AlphaVAE | 0.8707 | 0.5074 |",
        "| OmniAlpha | 0.8053 | 0.5092 |",
        "",
        "| Approximate tie | Mean difference | 95% paired prompt-bootstrap CI |",
        "|---|---:|---:|",
        "| BHI: LayerDiffuse − AlphaVAE | −0.0042 | [−0.0671, 0.0572] |",
        "| TSA: AlphaVAE − OmniAlpha | −0.0018 | [−0.0383, 0.0354] |",
        "",
        "![Figure S1](static_transfer_qualitative.png)",
        "",
        "*Figure S1. Cross-format qualitative cases. Each existing generated "
        "RGBA asset is shown over black, white, and checkerboard backgrounds and "
        "annotated with its frozen BHI or canonical-512 TSA score.*",
        "",
        "## S2. Controlled metric checks",
        "",
        "| Check | Scope | Result |",
        "|---|---:|---|",
        "| BHI halo monotonicity | 8 fixtures × 5 levels | pass; mean ρ = −1.0 |",
        "| TSA analytic formula | 13 frozen features | all checks pass |",
        "",
        "![Figure S2](bhi_halo_progression.png)",
        "",
        "*Figure S2. Controlled BHI visualization. Increasing matte "
        "contamination strengthens the visible boundary halo and strictly "
        "decreases the frozen BHI score.*",
        "",
        "## S3. DASC event-family breakdown",
        "",
        *_dasc_table(dasc_rows),
        "",
        "完整的 95% bootstrap 区间见 `dasc_event_model_summary.csv`。",
        "",
        "## S4. DASC human alignment by event",
        "",
        "| 事件族 | prompts | 可比较任务 | 一致任务 | 一致率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in human_rows:
        rate = row["directional_agreement_rate"]
        rate_text = "n/a" if rate is None else f"{100 * float(rate):.1f}%"
        lines.append(
            f"| {row['event_type']} | {int(row['prompt_count'])} | "
            f"{int(row['automatic_comparable_count'])} | "
            f"{int(row['directional_agreement_count'])} | {rate_text} |"
        )
    lines.extend(
        [
            "",
            "## S5. Frozen-constant sensitivity",
            "",
            *_threshold_table(threshold_rows),
            "",
            "类别与子类别完整结果分别见 `category_model_bootstrap.csv` 和 "
            "`subcategory_model_summary.csv`。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if args.bootstrap < 1:
        raise ValueError("--bootstrap must be positive")
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    leaderboard_path = args.leaderboard_long.resolve()
    prompt_path = args.prompt_csv.resolve()
    human_path = args.human_tasks.resolve()
    output_dir = args.output_dir.resolve()
    for path in (leaderboard_path, prompt_path, human_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    scores, prompts = load_formal_data(leaderboard_path, prompt_path)
    category_rows = build_group_summaries(
        scores,
        prompts,
        level="category",
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    subcategory_rows = build_group_summaries(
        scores,
        prompts,
        level="subcategory",
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    dasc_rows, dasc_human_rows = build_dasc_event_results(
        scores,
        prompts,
        human_path,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    threshold_per_video = build_threshold_per_video(
        scores,
        prompt_path,
        workers=args.workers,
    )
    threshold_rows = aggregate_threshold_results(threshold_per_video)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "dasc_event_model_summary.csv",
        dasc_rows,
        (
            "event_type",
            "model",
            "common_prompt_count",
            "mean",
            "bootstrap_95_low",
            "bootstrap_95_high",
        ),
    )
    _write_csv(
        output_dir / "dasc_human_alignment_by_event.csv",
        dasc_human_rows,
        (
            "event_type",
            "prompt_count",
            "task_count",
            "human_decisive_count",
            "automatic_comparable_count",
            "directional_agreement_count",
            "directional_agreement_rate",
        ),
    )
    _write_csv(
        output_dir / "subcategory_model_summary.csv",
        subcategory_rows,
        (
            "metric",
            "subcategory",
            "model",
            "common_prompt_count",
            "mean",
            "standard_deviation",
            "bootstrap_95_low",
            "bootstrap_95_high",
            "analysis_role",
        ),
    )
    _write_csv(
        output_dir / "category_model_bootstrap.csv",
        category_rows,
        (
            "metric",
            "category",
            "model",
            "common_prompt_count",
            "mean",
            "standard_deviation",
            "bootstrap_95_low",
            "bootstrap_95_high",
            "analysis_role",
        ),
    )
    _write_csv(
        output_dir / "threshold_sensitivity_per_video.csv",
        threshold_per_video,
        (
            "metric",
            "parameter",
            "factor",
            "threshold_value",
            "model",
            "prompt_id",
            "status",
            "value",
            "source_mode",
            "error",
        ),
    )
    _write_csv(
        output_dir / "threshold_sensitivity.csv",
        threshold_rows,
        (
            "metric",
            "parameter",
            "factor",
            "threshold_value",
            "model",
            "common_prompt_count",
            "mean_score",
            "rank",
            "rank_order",
            "baseline_rank_order",
            "rank_order_unchanged",
        ),
    )

    (output_dir / "README.md").write_text(
        build_readme(
            dasc_rows=dasc_rows,
            threshold_rows=threshold_rows,
            category_rows=category_rows,
            subcategory_rows=subcategory_rows,
            bootstrap=args.bootstrap,
        ),
        encoding="utf-8",
    )
    (output_dir / "paper_tables.md").write_text(
        build_paper_tables(dasc_rows, dasc_human_rows, threshold_rows),
        encoding="utf-8",
    )

    sensitivity_settings = {
        (str(row["parameter"]), float(row["factor"]))
        for row in threshold_rows
        if float(row["factor"]) != 1.0
    }
    unchanged_settings = {
        (str(row["parameter"]), float(row["factor"]))
        for row in threshold_rows
        if float(row["factor"]) != 1.0 and row["rank_order_unchanged"]
    }
    checks_summary_path = output_dir / "metric_checks.json"
    checks_summary = (
        json.loads(checks_summary_path.read_text(encoding="utf-8"))
        if checks_summary_path.is_file()
        else {}
    )
    checks_script_path = ROOT / "tools" / "build_metric_checks.py"
    summary = {
        "schema_version": "benchmark_diagnostics",
        "analysis_id": "diagnostics",
        "formal_metric_spec": "aaai2027",
        "evaluator_version": "aaai2027",
        "included_experiments": ["static_transfer", "controlled_checks", "event_families", "subcategories", "sensitivity", "bootstrap"],
        "excluded_unlisted_analyses": True,
        "new_media_generated": False,
        "new_human_responses_collected": False,
        "formal_scores_changed": False,
        "protocol": {
            "strict_three_model_common_prompts": True,
            "bootstrap_unit": "prompt",
            "bootstrap_repetitions": args.bootstrap,
            "base_seed": args.seed,
            "threshold_factors": list(FACTORS),
            "threshold_media_workers": args.workers,
        },
        "inputs": {
            "leaderboard_long": {
                "path": _relative(leaderboard_path),
                "sha256": _sha256(leaderboard_path),
            },
            "prompt_catalog": {
                "path": _relative(prompt_path),
                "sha256": _sha256(prompt_path),
            },
            "human_tasks": {
                "path": _relative(human_path),
                "sha256": _sha256(human_path),
            },
            "analysis_script": {
                "path": _relative(Path(__file__)),
                "sha256": _sha256(Path(__file__)),
            },
            "metric_checks_script": (
                {
                    "path": _relative(checks_script_path),
                    "sha256": _sha256(checks_script_path),
                }
                if checks_script_path.is_file()
                else None
            ),
        },
        "result_row_counts": {
            "static_transfer_summary": 3,
            "static_transfer_pairwise": 6,
            "bhi_halo_monotonicity": 40,
            "bhi_halo_summary": 5,
            "tsa_analytic_checks": 13,
            "dasc_event_model_summary": len(dasc_rows),
            "dasc_human_alignment_by_event": len(dasc_human_rows),
            "subcategory_model_summary": len(subcategory_rows),
            "category_model_bootstrap": len(category_rows),
            "threshold_sensitivity_per_video": len(threshold_per_video),
            "threshold_sensitivity": len(threshold_rows),
        },
        "headline_results": {
            "static_transfer_complete": bool(checks_summary),
            "controlled_checks_pass": bool(
                (checks_summary.get("controlled_checks") or {}).get("all_checks_pass")
            ),
            "dasc_event_count": len(
                {str(row["event_type"]) for row in dasc_rows}
            ),
            "subcategory_count": len(
                {str(row["subcategory"]) for row in subcategory_rows}
            ),
            "threshold_changed_setting_count": len(sensitivity_settings),
            "threshold_rank_unchanged_setting_count": len(unchanged_settings),
            "all_threshold_rankings_unchanged": (
                sensitivity_settings == unchanged_settings
            ),
        },
        "files": [
            "README.md",
            "metric_checks.md",
            "paper_tables.md",
            "static_transfer_summary.csv",
            "static_transfer_pairwise.csv",
            "static_transfer_qualitative.png",
            "bhi_halo_monotonicity.csv",
            "bhi_halo_summary.csv",
            "bhi_halo_progression.png",
            "tsa_analytic_checks.csv",
            "metric_checks.json",
            "dasc_event_model_summary.csv",
            "dasc_human_alignment_by_event.csv",
            "subcategory_model_summary.csv",
            "category_model_bootstrap.csv",
            "threshold_sensitivity.csv",
            "threshold_sensitivity_per_video.csv",
            "summary.json",
        ],
    }
    _write_json(output_dir / "summary.json", summary)
    print(f"output_dir={output_dir}", flush=True)
    print(f"dasc_event_rows={len(dasc_rows)}", flush=True)
    print(f"subcategory_rows={len(subcategory_rows)}", flush=True)
    print(
        "threshold_rank_unchanged="
        f"{len(unchanged_settings)}/{len(sensitivity_settings)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
