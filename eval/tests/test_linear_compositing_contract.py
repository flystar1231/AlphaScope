from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class LinearCompositingContractTests(unittest.TestCase):
    def test_white_preview_and_qwen_inspection_use_different_spaces(self) -> None:
        import numpy as np
        from PIL import Image

        from metric.core.config import load_config
        from metric.core.types import BenchmarkSample
        from metric.metrics.rgb_quality import _vlm_input

        repo = Path(__file__).resolve().parents[2]
        with patch.object(sys, "path", [str(repo), *sys.path]):
            from generation import normalize_rgba_run as normalizer

        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "source", Path(tmp) / "output"
            src = normalizer.output_paths(source, "sample")
            src["rgba_frames"].mkdir(parents=True)
            image = Image.new("RGBA", (2, 2), (0, 0, 0, 128))
            image.save(src["rgba_frames"] / "000000.png")
            normalizer.write_json(src["metadata"], {"generation": {"fps": 8}})

            # Inspect the pixels before lossy video encoding.
            with patch.object(normalizer, "write_rgb_mp4") as mp4, patch.object(
                normalizer, "write_rgba_webm"
            ):
                normalizer.process_prompt(
                    str(source), str(output), "sample", 1, 8, 2, 2, "ffmpeg"
                )

            paths = normalizer.output_paths(output, "sample")
            previews = {call.args[0]: call.args[1] for call in mp4.call_args_list}
            white = previews[paths["rendered_white"]]
            np.testing.assert_allclose(white, 127 / 255, atol=1e-6)

            generation = normalizer.load_metadata(paths["metadata"])["generation"]
            sample = BenchmarkSample("sample", "", {}, generation, "test", paths, output)
            frames, _, _ = _vlm_input(
                sample, load_config(device="cpu"), SimpleNamespace(runtime_cache={})
            )
            np.testing.assert_allclose(frames[:, :, 0, :], 0)
            np.testing.assert_allclose(frames[:, :, 1, :], 187 / 255, atol=1e-6)

            metadata = generation["normalization"]
            self.assertEqual(metadata["compositing_space"], "numeric_sRGB")
            self.assertEqual(metadata["rendered_preview_version"], "numeric_source_over")

    def test_half_alpha_is_composited_in_linear_light(self) -> None:
        import numpy as np

        from metric.core.video_io import composite, render_aware_composite

        rgb = np.zeros((1, 1, 3), dtype=np.float32)
        alpha = np.full((1, 1, 1), 0.5, dtype=np.float32)
        legacy_gamma = composite(rgb, alpha, (1.0, 1.0, 1.0))
        rendered = render_aware_composite(rgb, alpha, (1.0, 1.0, 1.0))

        self.assertAlmostEqual(float(legacy_gamma[0, 0, 0]), 0.5, places=6)
        self.assertGreater(float(rendered[0, 0, 0]), 0.73)
        self.assertLess(float(rendered[0, 0, 0]), 0.74)

    def test_linear_source_over_preserves_alpha_endpoints(self) -> None:
        import numpy as np

        from metric.core.video_io import render_aware_composite

        rgb = np.full((2, 3, 3), (0.2, 0.4, 0.8), dtype=np.float32)
        background = (0.8, 0.3, 0.1)
        transparent = render_aware_composite(
            rgb, np.zeros((2, 3, 1), dtype=np.float32), background
        )
        opaque = render_aware_composite(
            rgb, np.ones((2, 3, 1), dtype=np.float32), background
        )

        expected_background = np.floor(np.asarray(background) * 255.0 + 0.5) / 255.0
        expected_background = np.broadcast_to(expected_background, transparent.shape)
        expected_rgb = np.floor(rgb * 255.0 + 0.5) / 255.0
        np.testing.assert_allclose(transparent, expected_background, atol=1e-7)
        np.testing.assert_allclose(opaque, expected_rgb, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
