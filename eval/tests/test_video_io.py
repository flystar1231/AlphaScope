from __future__ import annotations

import unittest


class CompositeShapeTests(unittest.TestCase):
    def test_composite_preserves_single_frame_and_batch_shapes(self) -> None:
        import numpy as np

        from metric.core.video_io import composite

        frame_rgb = np.zeros((4, 5, 3), dtype=np.float32)
        frame_alpha = np.zeros((4, 5, 1), dtype=np.float32)
        batch_rgb = np.zeros((2, 4, 5, 3), dtype=np.float32)
        batch_alpha = np.zeros((2, 4, 5, 1), dtype=np.float32)

        frame = composite(frame_rgb, frame_alpha, (0.2, 0.4, 0.6))
        batch = composite(batch_rgb, batch_alpha, (0.2, 0.4, 0.6))

        self.assertEqual(frame.shape, frame_rgb.shape)
        self.assertEqual(batch.shape, batch_rgb.shape)
        np.testing.assert_allclose(frame[0, 0], (0.2, 0.4, 0.6))
        np.testing.assert_allclose(batch[0, 0, 0], (0.2, 0.4, 0.6))

    def test_render_aware_composite_preserves_single_frame_shape(self) -> None:
        import numpy as np

        from metric.core.video_io import render_aware_composite

        rgb = np.zeros((4, 5, 3), dtype=np.float32)
        alpha = np.zeros((4, 5, 1), dtype=np.float32)

        rendered = render_aware_composite(rgb, alpha, (0.5, 0.5, 0.5))

        self.assertEqual(rendered.shape, rgb.shape)


if __name__ == "__main__":
    unittest.main()
