#!/usr/bin/env python3
"""Refit the frozen TSA head and verify prompt-held-out human predictions."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/tsa"
VOTES = ROOT / "results/evaluations/metric_spec_1_23_0/evaluator_0_24_0/human_studies/ten_metric_human_alignment_20260726/per_task.csv"
FROZEN = ROOT / "eval/eval_model_weights/tsa_v7_formal.json"

def fit(pairs, l2):
    left = np.asarray([p[1] for p in pairs], dtype=np.float64)
    right = np.asarray([p[2] for p in pairs], dtype=np.float64)
    targets = np.array([p[3] for p in pairs])
    weight = np.array([p[4] for p in pairs])
    videos = np.stack((left, right), axis=1).reshape(-1, left.shape[1])
    mean = videos.mean(axis=0)
    scale = videos.std(axis=0)
    scale[scale < 1e-8] = 1
    matrix = (left - right) / scale

    def objective(beta):
        logits = matrix @ beta
        loss = weight @ (np.logaddexp(0, logits) - targets * logits) / weight.sum()
        penalty = l2 * (beta @ beta) / (2 * len(beta))
        grad = matrix.T @ (weight * (expit(np.clip(logits, -40, 40)) - targets)) / weight.sum()
        return loss + penalty, grad + l2 * beta / len(beta)

    res = minimize(objective, np.zeros(left.shape[1]), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(res.message)
    return mean, scale, res.x

def main():
    reference = json.loads(FROZEN.read_text())
    names = reference["feature_names"]
    with (DATA / "features.csv").open(newline="") as f:
        features = {(r["model"], r["prompt_id"]): np.array([float(r[n]) for n in names])
                    for r in csv.DictReader(f)}
    with VOTES.open(newline="") as f:
        tasks = [r for r in csv.DictReader(f) if r["metric"] == "TSA"]
    pairs = []
    for t in tasks:
        p = t["prompt_id"]
        pairs.append((p, features[t["model_1"], p], features[t["model_2"], p],
                      float(t["human_soft_target_model_1"]), 1.0))
    for c in json.loads((DATA / "constraints.json").read_text()):
        pairs.append((c["prompt_id"], c["left"], c["right"], 1.0, c["weight"]))
    mean, scale, beta = fit(pairs, reference["l2"])
    for values, key in ((mean, "mean"), (scale, "scale"), (beta, "weights")):
        np.testing.assert_allclose(values, reference[key], rtol=1e-6, atol=1e-7)
    max_gap = 0.0
    for held in sorted({r["prompt_id"] for r in tasks}):
        _, scale, beta = fit([pair for pair in pairs if pair[0] != held], reference["l2"])
        for t in tasks:
            if t["prompt_id"] == held:
                delta = (features[t["model_1"], held] - features[t["model_2"], held]) / scale
                max_gap = max(max_gap, abs(float(expit(delta @ beta)) - float(t["automatic_score_1"])))
    if max_gap > 1e-6:
        raise ValueError(f"LOPO probability mismatch: {max_gap}")
    print(f"Frozen head verified. All {len(tasks)} leave-one-prompt-out probabilities agree within {max_gap:.3g}.")

if __name__ == "__main__":
    main()
