from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from metric.core.config import load_config
from metric.core.types import BenchmarkSample
from metric.metrics.dasc import compute_dasc


@unittest.skipUnless(
    importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
    "OpenCV and NumPy are required for DASC",
)
class DASCEndpointReturnTest(unittest.TestCase):
    def _evaluate(self, base: Path, name: str, values: list[float]):
        import numpy as np
        from PIL import Image

        frames_dir = base / name
        frames_dir.mkdir()
        for index, value in enumerate(values):
            rgba = np.zeros((32, 32, 4), dtype=np.uint8)
            rgba[8:24, 8:24, :3] = (130, 200, 255)
            rgba[8:24, 8:24, 3] = int(round(255 * value))
            Image.fromarray(rgba, mode="RGBA").save(frames_dir / f"{index:06d}.png")
        sample = BenchmarkSample(
            prompt_id=name,
            prompt="an object appears briefly and then disappears",
            prompt_metadata={
                "dynamic_alpha_type": "appear_disappear",
                "target_objects": [],
            },
            generation_metadata={},
            model_name="unit",
            assets={"rgba_frames": frames_dir},
            run_dir=base,
        )
        return compute_dasc(sample, load_config(device="cpu"))

    def test_partial_fall_is_not_a_completed_appear_disappear_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            complete = self._evaluate(
                base,
                "complete",
                [0.0, 0.1, 0.3, 0.7, 1.0, 0.6, 0.1, 0.0],
            )
            incomplete = self._evaluate(
                base,
                "incomplete",
                [0.0, 0.1, 0.3, 0.7, 1.0, 0.96, 0.92, 0.88],
            )

        self.assertEqual(complete.status, "ok")
        self.assertEqual(incomplete.status, "ok")
        self.assertGreater(complete.value, incomplete.value)
        complete_return = complete.details["event_components"]["endpoint_return"]
        incomplete_return = incomplete.details["event_components"]["endpoint_return"]
        self.assertGreater(complete_return["score"], 0.90)
        self.assertLess(incomplete_return["score"], 0.10)
        self.assertGreater(incomplete.value, 0.0)
        self.assertLess(incomplete.value, 0.10)
        incomplete_cycle = incomplete.details["event_components"]["cycle_aggregation"]
        self.assertGreater(
            incomplete_cycle["partial_stage_score"],
            incomplete_cycle["strict_completion_score"],
        )
        self.assertEqual(incomplete_cycle["partial_stage_weight"], 0.10)
        self.assertEqual(
            complete.details["definition"],
            "structured_event_mechanism_and_partial_cycle_v6",
        )
        self.assertEqual(
            complete.details["formal_score_signal"],
            "alpha_v6_structured_events",
        )


if __name__ == "__main__":
    unittest.main()
