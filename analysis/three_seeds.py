#!/usr/bin/env python3
"""Verify follow-up prompt and seed coverage and recompute the three-seed summary."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics
import sys

from leaderboards import METRICS, MODELS, read_rows

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1234, 2345, 3456)

def catalog(path):
    ids = [r["prompt_id"] for r in read_rows(path)]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Repeated prompt ID in {path}")
    return set(ids)

def verify_seeds():
    original = catalog(ROOT / "eval/prompt/rgba_bench_core_v1_6.csv")
    expanded = catalog(ROOT / "data/expanded/prompt_catalog.csv")
    pooled = catalog(ROOT / "data/expanded/prompt_catalog_combined300.csv")
    paraphrases = catalog(ROOT / "data/paraphrases/prompt_catalog.csv")
    if len(original) != 150 or len(expanded) != 150 or len(paraphrases) != 81:
        raise ValueError("Unexpected catalog size")
    if original & expanded or original | expanded != pooled:
        raise ValueError("The pooled catalog must contain the two disjoint 150-prompt cohorts")
    expected = set()
    for cohort, prompts, seeds in (("original150", original, SEEDS),
                                   ("expand150", expanded, (1234,)), ("paraphrase81", paraphrases, (1234,))):
        expected.update((cohort, pid, model, seed) for pid in prompts for model in MODELS for seed in seeds)
    seen = set()
    for row in read_rows(ROOT / "data/followup_seeds.csv"):
        key = (row["cohort"], row["prompt_id"], row["model"], int(row["seed_group"]))
        if key in seen or int(row["actual_seed"]) != key[-1]:
            raise ValueError(f"Repeated or mismatched seed record: {key}")
        seen.add(key)
    if seen != expected:
        raise ValueError(f"Seed ledger differs from experiment design: {len(expected - seen)} missing, {len(seen - expected)} extra")

def summarize():
    groups = defaultdict(lambda: defaultdict(dict))
    for r in read_rows(ROOT / "results/followup/per_item.csv"):
        if r["cohort"] != "original150" or r["status"] != "ok":
            continue
        key = (r["model"], int(r["actual_seed"]))
        group = groups[r["metric"]][key]
        if r["prompt_id"] in group:
            raise ValueError(f"Duplicate prompt score for {key}")
        group[r["prompt_id"]] = float(r["value"])
    for metric in METRICS:
        groups_for_metric = groups[metric]
        keys = [(m, s) for m in MODELS for s in SEEDS]
        common = sorted(set.intersection(*(set(groups_for_metric[k]) for k in keys)))
        for model in MODELS:
            means = [statistics.mean(groups_for_metric[model, s][p] for p in common) for s in SEEDS]
            yield dict(metric=metric, model=model, n_common_all_seeds_models=len(common),
                       **{f"seed{s}": v for s, v in zip(SEEDS, means)}, mean=statistics.mean(means),
                       sd_across_seed_means=statistics.stdev(means), variance_across_seed_means=statistics.variance(means))

def main():
    verify_seeds()
    rows = list(summarize())
    reference = {(r["metric"], r["model"]): r for r in read_rows(ROOT / "results/followup/analysis/seed_mean_sd.csv")}
    reproduced = {(r["metric"], r["model"]): r for r in rows}
    for key, expected in reference.items():
        for field, value in expected.items():
            if field not in ("metric", "model") and not math.isclose(float(value), reproduced[key][field], abs_tol=1e-12):
                raise ValueError(f"Archived result differs: {key} {field}")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

if __name__ == "__main__":
    main()
