#!/usr/bin/env python3
"""Rebuild strict common-prompt leaderboards from the released per-item scores."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/main150"
MODELS = ("LayerFlow", "TransPixeler", "Wan-Alpha")
METRICS = ("ATC_interior", "ATC_boundary", "BHI", "TSA", "DASC", "TA", "Naturalness",
           "Aesthetic Quality", "Motion Smoothness", "Temporal Flickering")

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)

def summarize(rows):
    results = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        values = results[row["metric"]][row["model"]]
        prompt_id = row["prompt_id"]
        if prompt_id in values:
            raise ValueError(f"Repeated observation: {row['metric']} {row['model']} {prompt_id}")
        value = row["value"]
        values[prompt_id] = float(value) if row["status"] == "ok" and value else None
    for metric in METRICS:
        if metric not in results:
            continue
        models = results[metric]
        if set(models) != set(MODELS):
            raise ValueError(f"Incomplete model set for {metric}")
        routed = set.union(*(set(models[m]) for m in MODELS))
        valid = set.intersection(*({p for p, v in models[m].items() if v is not None} for m in MODELS))
        if not valid:
            raise ValueError(f"No common samples for {metric}")
        yield dict(metric=metric, routed_prompt_count=len(routed), common_prompt_count=len(valid),
                   **{m: statistics.mean(models[m][p] for p in sorted(valid)) for m in MODELS})


# The archive and the repeat runs share prompts but contain different clips.
RUN_COHORTS = {
    "rerun150": ("original150",),
    "new150": ("expand150",),
    "expanded300": ("original150", "expand150"),
    "paraphrases81": ("paraphrase81",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort", choices=("main150", *RUN_COHORTS), default="main150",
        help="Use main150 for Standard 150 or rerun150 for a fresh run on the same prompts.",
    )
    parser.add_argument("--seed", type=int, choices=(1234, 2345, 3456))
    args = parser.parse_args()
    if args.cohort == "main150":
        if args.seed is not None:
            parser.error("Standard 150 uses archived clips. Select rerun150 to choose a seed.")
        rows = read_rows(MAIN / "per_video_long.csv")
    else:
        seed = args.seed or 1234
        if seed != 1234 and args.cohort != "rerun150":
            parser.error("This cohort was evaluated at seed 1234 only.")
        cohorts = RUN_COHORTS[args.cohort]
        rows = (r for r in read_rows(ROOT / "results/seeded_runs/per_item.csv")
                if r["cohort"] in cohorts and int(r["seed_group"]) == seed)
    summary = list(summarize(rows))
    if not summary:
        parser.error("No matching observations.")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)

if __name__ == "__main__":
    main()
