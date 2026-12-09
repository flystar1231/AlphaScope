from __future__ import annotations

import unittest


class LinearCompositingContractTests(unittest.TestCase):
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
