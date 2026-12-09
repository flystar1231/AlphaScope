from __future__ import annotations
import importlib.util
import tempfile
import unittest
from pathlib import Path
from metric.core.config import load_config
from metric.core.types import BenchmarkSample
from metric.metrics.alpha_lowlevel import compute_atc_boundary, compute_bhi

PROMPT_ID = "rgba_formal_unit"


class AlphaBoundaryQualityTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
        "OpenCV and NumPy are required for ATC",
    )
    def test_atc_boundary_peak_retains_a_short_supported_event(self) -> None:
        import numpy as np
        from PIL import Image

        def write_sequence(path: Path, event_frame: int | None) -> None:
            path.mkdir()
            for frame_index in range(11):
                rgba = np.zeros((64, 64, 4), dtype=np.uint8)
                rgba[10:54, 10:54, :3] = (180, 80, 40)
                radius = 15 if frame_index == event_frame else 20
                rgba[32 - radius : 32 + radius, 32 - radius : 32 + radius, 3] = 255
                Image.fromarray(rgba, mode="RGBA").save(path / f"{frame_index:06d}.png")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stable_dir = base / "stable"
            event_dir = base / "event"
            write_sequence(stable_dir, None)
            write_sequence(event_dir, 5)
            config = load_config(device="cpu")
            stable_sample = BenchmarkSample(
                PROMPT_ID, "", {}, {}, "unit", {"rgba_frames": stable_dir}, base
            )
            event_sample = BenchmarkSample(
                PROMPT_ID, "", {}, {}, "unit", {"rgba_frames": event_dir}, base
            )
            stable = compute_atc_boundary(stable_sample, config)
            formal_event = compute_atc_boundary(event_sample, config)
            formal_recheck = compute_atc_boundary(event_sample, config)
        self.assertEqual(stable.status, "ok")
        self.assertGreater(stable.value, 0.99)
        self.assertEqual(formal_event.status, "ok")
        self.assertEqual(formal_recheck.status, "ok")
        self.assertAlmostEqual(formal_recheck.value, formal_event.value, places=12)
        self.assertLess(formal_event.value, 0.2)
        self.assertEqual(
            formal_event.details["score_mapping"]["temporal_reducer"],
            "maximum_spatially_supported_triplet_error",
        )
        self.assertFalse(
            formal_recheck.details["event_support"]["pixelwise_maximum_used"]
        )

    @unittest.skipUnless(
        importlib.util.find_spec("cv2")
        and importlib.util.find_spec("numpy")
        and importlib.util.find_spec("scipy"),
        "OpenCV, NumPy, and SciPy are required for BHI",
    )
    def test_bhi_local_composite_orders_clean_local_and_full_halo(self) -> None:
        import numpy as np
        from PIL import Image
        from metric.core.video_io import linear_to_srgb, srgb_to_linear

        def write_sequence(path: Path, contamination: str) -> None:
            path.mkdir()
            for frame_index in range(3):
                alpha = np.zeros((64, 64), dtype=np.float32)
                alpha[14:50, 14:50] = 0.5
                alpha[16:48, 16:48] = 1.0
                foreground = np.asarray([0.8, 0.35, 0.15], dtype=np.float32)
                rgb = np.zeros((64, 64, 3), dtype=np.float32)
                rgb[alpha > 0.0] = foreground
                affected = (alpha > 0.0) & (alpha < 1.0)
                if contamination == "localized":
                    affected[:, 32:] = False
                if contamination != "none":
                    rgb[affected] = linear_to_srgb(
                        alpha[affected, None] * srgb_to_linear(foreground)
                    )
                rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
                Image.fromarray(
                    np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGBA"
                ).save(path / f"{frame_index:06d}.png")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            directories = {name: base / name for name in ("none", "localized", "full")}
            for name, path in directories.items():
                write_sequence(path, name)
            config = load_config(device="cpu")
            results = {}
            for name, path in directories.items():
                sample = BenchmarkSample(
                    PROMPT_ID, "", {}, {}, "unit", {"rgba_frames": path}, base
                )
                results[name] = compute_bhi(sample, config)
        self.assertTrue(all((result.status == "ok" for result in results.values())))
        self.assertGreater(results["none"].value, results["localized"].value)
        self.assertGreater(results["localized"].value, results["full"].value)
        self.assertEqual(
            results["full"].details["perceptual_observation"],
            "maximum_oklab_residual_on_black_and_white_composites",
        )
        self.assertEqual(
            results["full"].details["definition"], "raw_rgba_local_composite_halo_v2"
        )
        self.assertEqual(
            results["full"].details["spatial_reducer"]["type"], "boundary_mean"
        )
        self.assertEqual(results["full"].details["temporal_reducer"]["type"], "maximum")
        self.assertTrue(
            results["full"].details["reference_coverage_is_diagnostic_only"]
        )
        self.assertGreater(results["full"].details["affected_boundary_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
