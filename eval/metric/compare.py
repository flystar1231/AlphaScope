#!/usr/bin/env python3
"""Build a model-comparison CSV from AlphaVBench evaluation summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metric import METRIC_SPEC_VERSION
from metric.core.registry import METRICS, OFFICIAL_METRIC_NAMES


def parse_eval_arg(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, path = value.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"empty model label in --eval {value!r}")
        return label, Path(path)
    path = Path(value)
    return path.name, path


def _summary_path(eval_path: Path) -> Path:
    return eval_path / "summary.json" if eval_path.is_dir() else eval_path


def load_summary(eval_path: Path) -> dict[str, Any]:
    path = _summary_path(eval_path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_video_records(eval_path: Path) -> dict[str, dict[str, Any]] | None:
    if not eval_path.is_dir():
        return None
    videos_dir = eval_path / "videos"
    if not videos_dir.exists():
        return None
    records = {}
    for path in sorted(videos_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        prompt_id = str(payload.get("prompt_id") or path.stem)
        records[prompt_id] = payload
    return records or None


def _usable_metric(record: dict[str, Any], metric: str) -> bool:
    payload = record.get("metrics", {}).get(metric)
    if not payload or payload.get("status") != "ok" or payload.get("value") is None:
        return False
    try:
        return math.isfinite(float(payload["value"]))
    except (TypeError, ValueError):
        return False


def build_comparison_rows(
    evals: list[tuple[str, Path]],
    required_metric_spec_version: str | None = METRIC_SPEC_VERSION,
) -> list[dict[str, Any]]:
    summaries = [(label, load_summary(path)) for label, path in evals]
    video_records = [(label, load_video_records(path)) for label, path in evals]
    use_common_subset = bool(video_records) and all(
        records is not None for _, records in video_records
    )
    if required_metric_spec_version is not None:
        for label, summary in summaries:
            version = summary.get("metric_spec_version")
            if version != required_metric_spec_version:
                raise ValueError(
                    f"{label} has metric_spec_version={version!r}; expected {required_metric_spec_version!r}"
                )

    metric_names: list[str] = []
    seen: set[str] = set()
    for name in OFFICIAL_METRIC_NAMES:
        if any(name in summary.get("metrics", {}) for _, summary in summaries):
            metric_names.append(name)
            seen.add(name)

    rows: list[dict[str, Any]] = []
    for metric in metric_names:
        direction = (
            METRICS[metric].direction if metric in METRICS else "higher_is_better"
        )
        if direction != "higher_is_better":
            raise ValueError(
                f"{metric} direction is {direction}; model comparison expects higher_is_better"
            )

        values: dict[str, float | None] = {}
        counts: list[int] = []
        individual_ok_counts: dict[str, int] = {}
        if use_common_subset:
            usable_sets = {}
            for label, records in video_records:
                assert records is not None
                usable_sets[label] = {
                    prompt_id
                    for prompt_id, record in records.items()
                    if _usable_metric(record, metric)
                }
                individual_ok_counts[label] = len(usable_sets[label])
            common_prompts = set.intersection(
                *(usable_sets[label] for label, _ in video_records)
            )
            for label, records in video_records:
                assert records is not None
                metric_values = [
                    float(records[prompt_id]["metrics"][metric]["value"])
                    for prompt_id in common_prompts
                ]
                values[label] = (
                    sum(metric_values) / len(metric_values) if metric_values else None
                )
            counts.append(len(common_prompts))
            subset_mode = "common_prompt_intersection"
        else:
            for label, summary in summaries:
                payload = summary.get("metrics", {}).get(metric)
                if payload is None or payload.get("mean") is None:
                    values[label] = None
                    continue
                values[label] = float(payload["mean"])
                if payload.get("count") is not None:
                    counts.append(int(payload["count"]))
            subset_mode = "aggregate_summary"

        present = [
            (label, value) for label, value in values.items() if value is not None
        ]
        if not present:
            continue
        best_model, best_value = max(present, key=lambda item: item[1])
        rows.append(
            {
                "metric": metric,
                "direction": direction,
                "sample_count": min(counts) if counts else "",
                "subset_mode": subset_mode,
                "individual_ok_counts": individual_ok_counts,
                "values": values,
                "best_model": best_model,
                "best_value": best_value,
            }
        )
    return rows


def _format_value(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def write_comparison_csv(
    path: Path, rows: list[dict[str, Any]], labels: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "metric",
                "direction",
                "sample_count",
                "subset_mode",
                "individual_ok_counts",
                *labels,
                "best_model",
                "best_value",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["metric"],
                    row["direction"],
                    row["sample_count"],
                    row["subset_mode"],
                    json.dumps(
                        row.get("individual_ok_counts", {}),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    *[_format_value(row["values"].get(label)) for label in labels],
                    row["best_model"],
                    _format_value(row["best_value"]),
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval",
        action="append",
        required=True,
        help="Evaluation summary source as MODEL=EVAL_DIR or MODEL=SUMMARY_JSON. Repeat for each model.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Output comparison CSV path."
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Allow comparing summaries whose metric_spec_version is not the current evaluator version.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evals = [parse_eval_arg(value) for value in args.eval]
    required_version = None if args.allow_version_mismatch else METRIC_SPEC_VERSION
    rows = build_comparison_rows(
        evals,
        required_metric_spec_version=required_version,
    )
    write_comparison_csv(args.output, rows, [label for label, _ in evals])
    print(f"Comparison written to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
