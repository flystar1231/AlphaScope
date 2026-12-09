"""Shared metric math helpers."""

from __future__ import annotations


def result_error(name: str, direction: str, exc: Exception):
    from metric.core.types import MetricResult

    message = str(exc).strip()
    error = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return MetricResult(
        name=name, value=None, direction=direction, status="error", error=error
    )


def safe_mean(values):
    import numpy as np

    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return float(np.mean(clean))


def binary_dilate(mask, radius: int):
    import cv2
    import numpy as np

    if radius <= 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def binary_erode(mask, radius: int):
    import cv2
    import numpy as np

    if radius <= 0:
        return mask.astype(bool)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
