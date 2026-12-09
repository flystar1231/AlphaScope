from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

from metric import EVALUATOR_VERSION, METRIC_SPEC_VERSION
from metric.core.config import DEFAULT_CONFIG
from metric.core.registry import METRICS, OFFICIAL_METRIC_NAMES, resolve_metric_names
from metric.metrics.rgb_quality import normalize_five_point_score


ROOT = Path(__file__).resolve().parents[1]


class FormalReleaseTests(unittest.TestCase):
    def test_frozen_versions(self) -> None:
        self.assertEqual(METRIC_SPEC_VERSION, "1.23.0")
        self.assertEqual(EVALUATOR_VERSION, "0.24.0")

    def test_exact_ten_metric_surface(self) -> None:
        expected = (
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
        self.assertEqual(OFFICIAL_METRIC_NAMES, expected)
        self.assertEqual(tuple(METRICS), expected)
        self.assertTrue(
            all(spec.value_range == (0.0, 1.0) for spec in METRICS.values())
        )

    def test_unknown_metrics_are_unavailable(self) -> None:
        with self.assertRaises(ValueError):
            resolve_metric_names(["not_a_formal_metric"])

    def test_five_point_public_normalization(self) -> None:
        self.assertEqual(normalize_five_point_score(1.0), 0.0)
        self.assertEqual(normalize_five_point_score(3.0), 0.5)
        self.assertEqual(normalize_five_point_score(5.0), 1.0)

    def test_formal_prompt_catalog(self) -> None:
        path = ROOT / "prompt/rgba_bench_core_v1_6.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 150)
        self.assertEqual(len({row["prompt_id"] for row in rows}), 150)
        self.assertEqual(len(rows[0]), 24)
        official = set(OFFICIAL_METRIC_NAMES)
        for row in rows:
            routed = set(json.loads(row["intended_metrics"]))
            self.assertTrue(routed)
            self.assertTrue(routed <= official)

    def test_yaml_matches_runtime_defaults(self) -> None:
        import yaml

        path = ROOT / "metric/config/defaults.yaml"
        self.assertEqual(yaml.safe_load(path.read_text(encoding="utf-8")), DEFAULT_CONFIG)

    def test_formal_tsa_anchor_asset(self) -> None:
        path = ROOT / "prompt/tsa_semantic_anchors_v1.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], "tsa_semantic_anchor_v1")
        self.assertEqual(payload["anchor_count"], 90)
        self.assertEqual(len(payload["anchors"]), 90)
        self.assertEqual(
            payload["score_role"],
            "formal_tsa_v7_prompt_conditioning_and_structural_evidence",
        )


if __name__ == "__main__":
    unittest.main()
