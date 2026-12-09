"""Run-level aggregation helpers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


def summarize(video_records: list[dict[str, Any]]) -> dict[str, Any]:
    metric_values: dict[str, list[float]] = {}
    by_category: dict[str, dict[str, list[float]]] = {}
    metric_status: dict[str, dict[str, int]] = {}
    category_status: dict[str, dict[str, dict[str, int]]] = {}
    metric_evaluability: dict[str, list[float]] = {}
    category_evaluability: dict[str, dict[str, list[float]]] = {}
    invalid = 0
    for record in video_records:
        if not record.get("valid", False):
            invalid += 1
        category = record.get("prompt_metadata", {}).get("category", "unknown")
        for name, result in record.get("metrics", {}).items():
            status = str(result.get("status") or "unknown")
            metric_status.setdefault(name, {}).setdefault(status, 0)
            metric_status[name][status] += 1
            category_status.setdefault(category, {}).setdefault(name, {}).setdefault(
                status, 0
            )
            category_status[category][name][status] += 1
            evaluability = (result.get("details") or {}).get("evaluability")
            if isinstance(evaluability, (int, float)) and math.isfinite(
                float(evaluability)
            ):
                value = float(evaluability)
                metric_evaluability.setdefault(name, []).append(value)
                category_evaluability.setdefault(category, {}).setdefault(
                    name, []
                ).append(value)
            if status != "ok" or result.get("value") is None:
                continue
            value = float(result["value"])
            metric_values.setdefault(name, []).append(value)
            by_category.setdefault(category, {}).setdefault(name, []).append(value)

    def payload(
        values: list[float], statuses: dict[str, int], evaluability: list[float]
    ) -> dict[str, Any]:
        return {
            "mean": mean(values) if values else None,
            "count": len(values),
            "ok_count": statuses.get("ok", 0),
            "skipped_count": statuses.get("skipped", 0),
            "error_count": statuses.get("error", 0),
            "invalid_count": statuses.get("invalid", 0),
            "evaluability_mean": mean(evaluability) if evaluability else None,
            "evaluability_count": len(evaluability),
        }

    return {
        "video_count": len(video_records),
        "invalid_count": invalid,
        "metrics": {
            name: payload(
                metric_values.get(name, []),
                metric_status.get(name, {}),
                metric_evaluability.get(name, []),
            )
            for name in sorted(metric_status)
        },
        "by_category": {
            category: {
                name: payload(
                    by_category.get(category, {}).get(name, []),
                    category_status.get(category, {}).get(name, {}),
                    category_evaluability.get(category, {}).get(name, []),
                )
                for name in sorted(category_status.get(category, {}))
            }
            for category in sorted(category_status)
        },
        "metric_status_counts": {
            name: dict(statuses) for name, statuses in sorted(metric_status.items())
        },
    }


def write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "group",
                "category",
                "metric",
                "mean",
                "count",
                "ok_count",
                "skipped_count",
                "error_count",
                "invalid_count",
                "evaluability_mean",
                "evaluability_count",
            ]
        )
        for name, payload in summary["metrics"].items():
            writer.writerow(
                [
                    "all",
                    "",
                    name,
                    payload["mean"],
                    payload["count"],
                    payload.get("ok_count", payload["count"]),
                    payload.get("skipped_count", 0),
                    payload.get("error_count", 0),
                    payload.get("invalid_count", 0),
                    payload.get("evaluability_mean"),
                    payload.get("evaluability_count", 0),
                ]
            )
        for category, metrics in summary["by_category"].items():
            for name, payload in metrics.items():
                writer.writerow(
                    [
                        "category",
                        category,
                        name,
                        payload["mean"],
                        payload["count"],
                        payload.get("ok_count", payload["count"]),
                        payload.get("skipped_count", 0),
                        payload.get("error_count", 0),
                        payload.get("invalid_count", 0),
                        payload.get("evaluability_mean"),
                        payload.get("evaluability_count", 0),
                    ]
                )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
