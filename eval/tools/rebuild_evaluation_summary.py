#!/usr/bin/env python3
"""Rebuild an evaluation summary from completed per-video JSON records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metric.core.aggregation import summarize, write_json, write_summary_csv


def _infer_run_dir(records: list[dict]) -> str | None:
    for record in records:
        assets = record.get("assets") or {}
        for key in ("alpha", "foreground_rgb", "rendered_white"):
            value = assets.get(key)
            if value:
                return str(Path(value).resolve().parent.parent)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--expected-video-count", type=int)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()

    eval_dir = args.eval_dir.resolve()
    paths = sorted((eval_dir / "videos").glob("*.json"))
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    prompt_ids = [str(record.get("prompt_id")) for record in records]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("duplicate prompt_id records found")
    if (
        args.expected_video_count is not None
        and len(records) != args.expected_video_count
    ):
        raise ValueError(
            f"expected {args.expected_video_count} video records, found {len(records)}"
        )

    config_payload = json.loads((eval_dir / "config.json").read_text(encoding="utf-8"))
    config = config_payload["config"]
    metadata = config_payload["result_metadata"]

    summary = summarize(records)
    summary["metric_spec_version"] = config["metric_spec_version"]
    summary["evaluator_version"] = config["evaluator_version"]
    summary["ta_judge_prompt_id"] = metadata["ta_judge_prompt_id"]
    summary["naturalness_judge_prompt_id"] = metadata["naturalness_judge_prompt_id"]
    summary["vlm_inspection_view_id"] = metadata["vlm_inspection_view_id"]
    summary["result_metadata"] = metadata
    run_dir = str(args.run_dir.resolve()) if args.run_dir else _infer_run_dir(records)
    if run_dir is not None:
        summary["run_dir"] = run_dir

    write_json(eval_dir / "summary.json", summary)
    write_summary_csv(eval_dir / "summary.csv", summary)
    print(f"Rebuilt summary from {len(records)} records: {eval_dir}")


if __name__ == "__main__":
    main()
