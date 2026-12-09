from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from metric.models.tsa_v7 import (
    TSA_V7_FEATURE_NAMES,
    TSA_V7_FORMAL_VERSION,
    TSA_V7_MODEL_PATH,
    load_tsa_v7_model,
)


class TsaV7FormalArtifactTest(unittest.TestCase):
    def test_formal_artifact_freezes_passing_human_alignment(self) -> None:
        payload = json.loads(TSA_V7_MODEL_PATH.read_text(encoding="utf-8"))
        self.assertTrue(payload["formal_metric_enabled"])
        self.assertEqual(payload["tsa_version"], TSA_V7_FORMAL_VERSION)
        self.assertEqual(tuple(payload["feature_names"]), TSA_V7_FEATURE_NAMES)
        self.assertGreaterEqual(
            payload["human_validation"]["overall"]["strict_accuracy"], 0.70
        )
        self.assertTrue(
            all(
                row["strict_accuracy"] >= 0.60
                for row in payload["human_validation"]["by_contract"].values()
            )
        )
        self.assertNotIn("model_identity", payload["feature_names"])
        self.assertNotIn("prompt_identifier", payload["feature_names"])
        self.assertIsNone(payload["inference_feature_clip"])

    def test_public_latent_preserves_pairwise_probability(self) -> None:
        import numpy as np

        model, _ = load_tsa_v7_model()
        left = np.asarray(model.mean, dtype=np.float64).copy()
        right = np.asarray(model.mean, dtype=np.float64).copy()
        left[0] += model.scale[0] * 0.5
        right[4] -= model.scale[4] * 0.25
        delta = model.latent_score(left) - model.latent_score(right)
        expected = 1.0 / (1.0 + math.exp(-delta))
        self.assertAlmostEqual(model.pair_probability(left, right), expected, places=12)

    def test_model_path_is_tracked_package_asset(self) -> None:
        self.assertEqual(
            TSA_V7_MODEL_PATH,
            Path(__file__).resolve().parents[1] / "metric/models/tsa_v7_formal.json",
        )
        self.assertTrue(TSA_V7_MODEL_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
