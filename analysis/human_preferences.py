#!/usr/bin/env python3
"""Recompute the human comparison table from anonymous task-level counts."""
import csv
import math
from pathlib import Path
from collections import Counter, defaultdict
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726"
METRICS = ("ATC_interior", "ATC_boundary", "BHI", "TSA", "DASC", "TA", "Naturalness",
           "Aesthetic Quality", "Motion Smoothness", "Temporal Flickering")
VOTES = ("model_1_vote_count", "model_2_vote_count", "tie_vote_count", "uncertain_vote_count")

def prompt_interval(contributions, seed):
    """Same sorted prompt clusters, RNG, resample count and linear quantiles as the study."""
    clusters = [contributions[p] for p in sorted(contributions)]
    rng = random.Random(seed)
    rates = []
    for _ in range(20_000):
        correct = total = 0
        for _ in clusters:
            hits, n = clusters[rng.randrange(len(clusters))]
            correct += hits
            total += n
        if total:
            rates.append(correct / total)
    quantiles = statistics.quantiles(rates, n=1000, method="inclusive")
    return quantiles[24], quantiles[974]

def summarize(rows, seed):
    category_totals = Counter()
    pairwise_matches = 0
    eligible_heldout = matched_heldout = 0
    by_prompt = defaultdict(lambda: [0, 0])
    majority_by_pair = Counter()
    majority_by_pair_prompt = Counter()
    comparable = []
    decisive = 0
    for r in rows:
        counts = [int(r[key]) for key in VOTES]
        if min(counts) < 0 or sum(counts) != 3:
            raise ValueError(f"Invalid vote counts for task {r['task_id']}")
        pairwise_matches += sum(n * (n - 1) for n in counts)
        category_totals.update(dict(enumerate(counts)))
        for n in counts[:2]:
            if n >= 2:
                eligible_heldout += math.comb(n, 2)
                if n == 3:
                    matched_heldout += 3
        prompt = r["prompt_id"]
        by_prompt[prompt]
        if max(counts[:2]) < 2:
            continue
        decisive += 1
        outcome = int(counts[1] > counts[0])
        pair = (r["model_1"], r["model_2"])
        majority_by_pair[pair, outcome] += 1
        majority_by_pair_prompt[pair, prompt, outcome] += 1
        if r["automatic_score_1"] == "" or r["automatic_score_2"] == "":
            continue
        first, second = float(r["automatic_score_1"]), float(r["automatic_score_2"])
        if first == second:
            continue
        by_prompt[prompt][0] += (int(second > first) == outcome)
        by_prompt[prompt][1] += 1
        comparable.append((pair, prompt, outcome))
    expected = sum((n / (3 * len(rows))) ** 2 for n in category_totals.values())
    observed = pairwise_matches / (6 * len(rows))
    kappa = (observed - expected) / (1 - expected)
    correct = sum(v[0] for v in by_prompt.values())
    count = len(comparable)
    base_correct = 0
    for pair, prompt, outcome in comparable:
        train = [majority_by_pair[pair, k] - majority_by_pair_prompt[pair, prompt, k] for k in (0, 1)]
        base_correct += (int(train[1] >= train[0]) == outcome)
    low, high = prompt_interval(by_prompt, seed)
    return {"tasks": len(rows), "decisive": decisive, "covered": count, "correct": correct,
            "coverage": count / decisive, "agreement": correct / count, "pair_base": base_correct / count,
            "CI_low": low, "CI_high": high, "fleiss_kappa": kappa,
            "heldout_human_agreement": matched_heldout / eligible_heldout}

def main():
    with (STUDY / "per_task.csv").open(encoding="utf-8-sig", newline="") as file:
        grouped = defaultdict(list)
        for task in csv.DictReader(file):
            grouped[task["metric"]].append(task)
    with (STUDY / "per_metric.csv").open(encoding="utf-8-sig", newline="") as file:
        expected = {r["metric"]: r for r in csv.DictReader(file)}
    assert set(grouped) == set(expected) == set(METRICS)
    outputs = []
    for i, metric in enumerate(METRICS):
        stats = summarize(grouped[metric], 20260726 + i)
        for key, column in (("coverage", "directional_coverage_on_human_decisive_rate"),
                            ("agreement", "directional_agreement_rate"), ("fleiss_kappa", "fleiss_kappa_4way"),
                            ("CI_low", "directional_prompt_bootstrap_95_low"),
                            ("CI_high", "directional_prompt_bootstrap_95_high")):
            if not math.isclose(stats[key], float(expected[metric][column]), abs_tol=1e-12):
                raise ValueError(f"{metric} {key} differs from the archived result")
        outputs.append(dict(metric=metric, **stats))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(outputs[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(outputs)

if __name__ == "__main__":
    main()
