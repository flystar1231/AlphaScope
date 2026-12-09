"""Prompt CSV and output metadata loading."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from metric.core.output_resolver import canonical_assets
from metric.core.types import BenchmarkSample


JSON_FIELDS = {"target_objects", "object_alpha_binding", "intended_metrics"}
BOOL_FIELDS = {"stable_alpha", "multi_object", "intentional_rgb_modulation"}


def parse_prompt_value(key: str, value: Any) -> Any:
    if value is None:
        return value
    if key in JSON_FIELDS:
        if value == "":
            return [] if key != "object_alpha_binding" else {}
        return json.loads(value)
    if key in BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() == "true"
    return value


def load_prompt_csv(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed = {key: parse_prompt_value(key, value) for key, value in row.items()}
            prompt_id = str(parsed["prompt_id"])
            rows[prompt_id] = parsed
    return rows


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_sample(
    run_dir: Path, prompt_id: str, prompt_row: dict[str, Any]
) -> BenchmarkSample:
    metadata_path = run_dir / "metadata" / f"{prompt_id}.json"
    metadata: dict[str, Any] = {}
    load_error: str | None = None
    if metadata_path.exists():
        try:
            metadata = load_json(metadata_path)
        except json.JSONDecodeError as exc:
            load_error = f"metadata_json_error: {exc}"
    else:
        load_error = "missing_metadata"

    prompt_metadata = dict(metadata.get("prompt_metadata") or {})
    for key, value in prompt_row.items():
        prompt_metadata[key] = value

    generation_metadata = dict(metadata.get("generation") or {})
    assets = canonical_assets(run_dir, prompt_id)
    return BenchmarkSample(
        prompt_id=prompt_id,
        prompt=str(prompt_metadata.get("prompt") or prompt_row.get("prompt") or ""),
        prompt_metadata=prompt_metadata,
        generation_metadata=generation_metadata,
        model_name=str(metadata.get("model") or run_dir.name),
        assets=assets,
        run_dir=run_dir,
        load_error=load_error,
    )


def iter_samples(run_dir: Path, prompt_csv: Path) -> list[BenchmarkSample]:
    prompts = load_prompt_csv(prompt_csv)
    return [load_sample(run_dir, prompt_id, row) for prompt_id, row in prompts.items()]


def intended_metrics(sample: BenchmarkSample) -> list[str]:
    metrics = sample.prompt_metadata.get("intended_metrics", [])
    if isinstance(metrics, str):
        return json.loads(metrics)
    return list(metrics)
