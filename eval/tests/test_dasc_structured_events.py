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
class DASCStructuredEventTest(unittest.TestCase):
    def _evaluate(
        self,
        base: Path,
        name: str,
        dynamic_type: str,
        alpha_frames,
    ):
        import numpy as np
        from PIL import Image

        frames_dir = base / name
        frames_dir.mkdir()
        for index, alpha in enumerate(alpha_frames):
            rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
            rgba[..., :3] = (180, 210, 240)
            rgba[..., 3] = np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(rgba, mode="RGBA").save(frames_dir / f"{index:06d}.png")
        sample = BenchmarkSample(
            prompt_id=name,
            prompt=f"an object is {dynamic_type}",
            prompt_metadata={
                "dynamic_alpha_type": dynamic_type,
                "target_objects": [],
            },
            generation_metadata={},
            model_name="unit",
            assets={"rgba_frames": frames_dir},
            run_dir=base,
        )
        return compute_dasc(sample, load_config(device="cpu"))

    def test_dispersing_requires_spatial_dispersal_evidence(self) -> None:
        import numpy as np

        fixed_fade = []
        true_dispersion = []
        for index in range(8):
            opacity = 1.0 - 0.09 * index
            fixed = np.zeros((64, 64), dtype=np.float32)
            fixed[22:42, 22:42] = opacity
            fixed_fade.append(fixed)

            radius = 6 + 2 * index
            dispersed = np.zeros((64, 64), dtype=np.float32)
            dispersed[
                32 - radius : 32 + radius,
                32 - radius : 32 + radius,
            ] = opacity
            true_dispersion.append(dispersed)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fade = self._evaluate(
                base,
                "fixed_fade",
                "dispersing",
                fixed_fade,
            )
            dispersion = self._evaluate(
                base,
                "true_dispersion",
                "dispersing",
                true_dispersion,
            )

        self.assertEqual(fade.status, "ok")
        self.assertEqual(dispersion.status, "ok")
        self.assertGreater(dispersion.value, fade.value)
        self.assertLess(fade.value, 1e-6)
        components = dispersion.details["event_components"]
        self.assertGreater(
            components["dispersal_structure"]["score"],
            0.0,
        )
        self.assertEqual(
            components["structured_event_aggregation"]["primary"],
            "dispersal_structure",
        )

    def test_dissolving_requires_breakup_evidence(self) -> None:
        import numpy as np

        fixed_fade = []
        breakup = []
        island_mask = np.zeros((64, 64), dtype=bool)
        for top in range(20, 44, 6):
            for left in range(20, 44, 6):
                island_mask[top : top + 3, left : left + 3] = True

        for index in range(8):
            opacity = 1.0 - 0.08 * index
            fixed = np.zeros((64, 64), dtype=np.float32)
            fixed[20:44, 20:44] = opacity
            fixed_fade.append(fixed)

            frame = np.zeros((64, 64), dtype=np.float32)
            if index < 2:
                frame[20:44, 20:44] = opacity
            else:
                frame[island_mask] = opacity
            breakup.append(frame)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fade = self._evaluate(
                base,
                "fixed_dissolve_fade",
                "dissolving",
                fixed_fade,
            )
            dissolved = self._evaluate(
                base,
                "structured_breakup",
                "dissolving",
                breakup,
            )

        self.assertEqual(fade.status, "ok")
        self.assertEqual(dissolved.status, "ok")
        self.assertGreater(dissolved.value, fade.value)
        self.assertLess(fade.value, 1e-6)
        components = dissolved.details["event_components"]
        self.assertGreater(
            components["breakup_structure"]["score"],
            0.0,
        )
        self.assertEqual(
            components["structured_event_aggregation"]["primary"],
            "breakup_structure",
        )


if __name__ == "__main__":
    unittest.main()
