#!/usr/bin/env python3
"""Run an AlphaScope metric evaluation."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metric.core.aggregation import summarize, write_json, write_summary_csv
from metric.core.config import config_to_json, load_config
from metric.core.dataset import intended_metrics, iter_samples
from metric.core.evaluation_layout import evaluation_dir
from metric.core.output_resolver import assert_canonical_run_dir
from metric.core.registry import METRICS, resolve_metric_names, route_metrics
from metric.core.types import BenchmarkSample, MetricResult
from metric.core.validation import validate_sample
from metric.models import available_models
from metric.models.adapters import ModelContext


REUSABLE_METRICS = frozenset(METRICS)


def _reuse_record_matches_sample(
    reuse_record: dict[str, Any], sample: BenchmarkSample
) -> bool:
    """Require reuse to refer to the same prompt and source run."""

    if str(reuse_record.get("prompt") or "").strip() != sample.prompt.strip():
        return False
    if str(reuse_record.get("model") or "") != sample.model_name:
        return False
    if (reuse_record.get("generation") or {}) != sample.generation_metadata:
        return False
    source_assets = reuse_record.get("assets") or {}
    source_rgba = source_assets.get("rgba_frames")
    if not source_rgba:
        return False
    return Path(source_rgba).resolve() == sample.assets["rgba_frames"].resolve()


def _is_reusable_metric(
    name: str,
    reuse_record: dict[str, Any] | None,
    current_spec: str,
    sample: BenchmarkSample | None = None,
) -> bool:
    if (
        not reuse_record
        or name not in REUSABLE_METRICS
        or name not in reuse_record.get("metrics", {})
    ):
        return False
    return bool(
        str(reuse_record.get("metric_spec_version") or "") == current_spec
        and sample is not None
        and _reuse_record_matches_sample(reuse_record, sample)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Canonical run directory that directly contains metadata/ and rgba_frames/.",
    )
    parser.add_argument(
        "--prompt-csv", type=Path, required=True, help="Prompt CSV used for the run."
    )
    parser.add_argument(
        "--eval-name", required=True, help="Evaluation output folder name."
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path("evaluations"),
        help=(
            "Base output root. Results are automatically written below "
            "metric_spec_<version>/evaluator_<version>/runs/."
        ),
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["all"],
        help="One or more of the ten formal metric names, or 'all'.",
    )
    parser.add_argument(
        "--device", default="cuda", help="Device string for model-backed metrics."
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="Optional YAML config override."
    )
    parser.add_argument(
        "--prompt-id",
        action="append",
        help="Restrict evaluation to one or more prompt ids.",
    )
    parser.add_argument(
        "--reuse-eval-dir",
        type=Path,
        default=None,
        help="Existing evaluation directory whose unchanged metric JSON payloads can be copied into this run.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue if one sample raises outside metric guards.",
    )
    return parser.parse_args()


def _path_json(paths: dict[str, Path]) -> dict[str, str]:
    return {key: str(value) for key, value in paths.items()}


def invalid_metric(name: str, reason: str) -> MetricResult:
    spec = METRICS[name]
    return MetricResult(
        name=name, value=None, direction=spec.direction, status="invalid", error=reason
    )


def result_metadata(config, model_registry_snapshot: dict[str, bool]) -> dict[str, Any]:
    public_config = config_to_json(config)
    selected_model_keys = {
        str(value) for value in public_config["models"].values() if value
    }
    if public_config["vlm"].get("model_key"):
        selected_model_keys.add(str(public_config["vlm"]["model_key"]))
    return {
        "metric_spec_version": config.metric_spec_version,
        "evaluator_version": config.evaluator_version,
        "public_metric_value_range": [0.0, 1.0],
        "public_metric_direction": "higher_is_better",
        "sample_frames": config.sample_frames,
        "thresholds": dict(public_config["thresholds"]),
        "dasc_gamma": dict(config.dasc_gamma),
        "ta_judge_prompt_id": config.vlm.get("ta_judge_prompt_id"),
        "naturalness_judge_prompt_id": config.vlm.get("naturalness_judge_prompt_id"),
        "vlm_inspection_view_id": config.vlm.get("inspection_view_id"),
        "tsa_version": config.vlm.get("tsa_version"),
        "tsa_anchor_path": config.vlm.get("tsa_anchor_path"),
        "tsa_anchor_sample_frames": config.vlm.get("tsa_anchor_sample_frames"),
        "tsa_position_protocol": config.vlm.get("tsa_position_protocol"),
        "rgb_transfer": "sRGB",
        "alpha_association": "straight_unassociated",
        "inspection_compositing_space": "linear_sRGB",
        "vlm_model_key": config.vlm.get("model_key"),
        "vlm_model_path": config.vlm.get("model_path"),
        "vlm_dtype": config.vlm.get("dtype"),
        "vlm_input_mode": config.vlm.get("input_mode", "images"),
        "vlm_do_sample": config.vlm.get("do_sample"),
        "models": dict(public_config["models"]),
        "model_registry_snapshot": {
            key: value
            for key, value in model_registry_snapshot.items()
            if key in selected_model_keys
        },
    }


def evaluate_sample(
    sample: BenchmarkSample,
    config,
    context: ModelContext,
    requested: list[str] | None,
    metadata: dict[str, Any],
    reuse_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validation = validate_sample(sample, config.thresholds)
    intended = intended_metrics(sample)
    metric_names = route_metrics(intended, requested)
    metric_payloads: dict[str, Any] = {}

    if not validation.valid:
        reason = "; ".join(validation.reasons)
        for name in metric_names:
            payload = invalid_metric(name, reason).to_json()
            payload["dimension"] = METRICS[name].dimension
            payload["value_range"] = list(METRICS[name].value_range)
            metric_payloads[name] = payload
    else:
        for name in metric_names:
            spec = METRICS[name]
            reusable = _is_reusable_metric(
                name, reuse_record, config.metric_spec_version, sample
            )
            if reusable:
                payload = dict(reuse_record["metrics"][name])
                payload["direction"] = spec.direction
                payload.setdefault("details", {})
                payload["reused"] = True
                payload["reused_from_metric_spec_version"] = reuse_record.get(
                    "metric_spec_version"
                )
                payload["reused_from_evaluator_version"] = reuse_record.get(
                    "evaluator_version"
                )
            else:
                result = spec.fn(sample, config, context)
                payload = result.to_json()
            if payload.get("status") == "ok" and payload.get("value") is not None:
                value = float(payload["value"])
                low, high = spec.value_range
                if (
                    not math.isfinite(value)
                    or value < low - 1e-12
                    or value > high + 1e-12
                ):
                    raise ValueError(
                        f"{name} returned {value}, outside its formal "
                        f"[{low}, {high}] value range"
                    )
            payload["dimension"] = spec.dimension
            payload["value_range"] = list(spec.value_range)
            metric_payloads[name] = payload

    return {
        "prompt_id": sample.prompt_id,
        "model": sample.model_name,
        "valid": validation.valid,
        "invalid_reasons": list(validation.reasons),
        "warnings": list(validation.warnings),
        "prompt": sample.prompt,
        "prompt_metadata": sample.prompt_metadata,
        "generation": sample.generation_metadata,
        "assets": _path_json(sample.assets),
        "metrics": metric_payloads,
        "metric_spec_version": config.metric_spec_version,
        "evaluator_version": config.evaluator_version,
        "ta_judge_prompt_id": metadata["ta_judge_prompt_id"],
        "naturalness_judge_prompt_id": metadata["naturalness_judge_prompt_id"],
        "vlm_inspection_view_id": metadata["vlm_inspection_view_id"],
        "result_metadata": metadata,
    }


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    run_dir = args.run_dir.resolve()
    prompt_csv = args.prompt_csv.resolve()
    assert_canonical_run_dir(run_dir)

    config = load_config(args.config, device=args.device)
    eval_dir = evaluation_dir(
        args.eval_root.resolve(),
        config.metric_spec_version,
        config.evaluator_version,
        args.eval_name,
    )
    requested = resolve_metric_names(args.metrics)
    context = ModelContext(config=config)
    context.runtime_cache["eval_dir"] = str(eval_dir)
    model_registry_snapshot = available_models()
    metadata = result_metadata(config, model_registry_snapshot)
    samples = iter_samples(run_dir, prompt_csv)
    if args.prompt_id:
        allowed = set(args.prompt_id)
        samples = [sample for sample in samples if sample.prompt_id in allowed]

    videos_dir = eval_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        eval_dir / "config.json",
        {
            "created_at_unix": time.time(),
            "run_dir": str(run_dir),
            "prompt_csv": str(prompt_csv),
            "eval_name": args.eval_name,
            "requested_metrics": args.metrics,
            "config": config_to_json(config),
            "result_metadata": metadata,
            "model_registry_snapshot": model_registry_snapshot,
            "reuse_eval_dir": str(args.reuse_eval_dir.resolve())
            if args.reuse_eval_dir
            else None,
        },
    )

    reuse_records: dict[str, dict[str, Any]] = {}
    if args.reuse_eval_dir:
        reuse_videos_dir = args.reuse_eval_dir.resolve() / "videos"
        if not reuse_videos_dir.exists():
            raise FileNotFoundError(
                f"--reuse-eval-dir has no videos/ directory: {reuse_videos_dir}"
            )
        for path in reuse_videos_dir.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            prompt_id = str(payload.get("prompt_id") or path.stem)
            reuse_records[prompt_id] = payload

    records: list[dict[str, Any]] = []
    for sample in samples:
        try:
            record = evaluate_sample(
                sample,
                config,
                context,
                requested,
                metadata,
                reuse_records.get(sample.prompt_id),
            )
        except Exception as exc:
            if not args.continue_on_error:
                raise
            record = {
                "prompt_id": sample.prompt_id,
                "model": sample.model_name,
                "valid": False,
                "invalid_reasons": [str(exc)],
                "warnings": [],
                "prompt": sample.prompt,
                "prompt_metadata": sample.prompt_metadata,
                "generation": sample.generation_metadata,
                "assets": _path_json(sample.assets),
                "metrics": {},
                "metric_spec_version": config.metric_spec_version,
                "evaluator_version": config.evaluator_version,
                "ta_judge_prompt_id": metadata["ta_judge_prompt_id"],
                "naturalness_judge_prompt_id": metadata["naturalness_judge_prompt_id"],
                "vlm_inspection_view_id": metadata["vlm_inspection_view_id"],
                "result_metadata": metadata,
            }
        write_json(videos_dir / f"{sample.prompt_id}.json", record)
        records.append(record)
        print(f"[done] {sample.prompt_id}", flush=True)

    summary = summarize(records)
    summary["metric_spec_version"] = config.metric_spec_version
    summary["evaluator_version"] = config.evaluator_version
    summary["ta_judge_prompt_id"] = metadata["ta_judge_prompt_id"]
    summary["naturalness_judge_prompt_id"] = metadata["naturalness_judge_prompt_id"]
    summary["vlm_inspection_view_id"] = metadata["vlm_inspection_view_id"]
    summary["result_metadata"] = metadata
    summary["run_dir"] = str(run_dir)
    write_json(eval_dir / "summary.json", summary)
    write_summary_csv(eval_dir / "summary.csv", summary)
    print(f"Evaluation written to {eval_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
