"""Prompt-anchored structural evidence for formal TSA-v7."""

from __future__ import annotations

import math
from typing import Any

from metric.tsa_anchors import ANCHOR_SCHEMA_VERSION, TSASemanticAnchor


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _component_and_hole_features(mask, min_area: int) -> dict[str, float]:
    import cv2
    import numpy as np

    binary = np.asarray(mask, dtype=np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    component_areas = [
        int(stats[index, cv2.CC_STAT_AREA])
        for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_area
    ]
    component_count = len(component_areas)
    support_area = max(int(binary.sum()), 1)
    largest_component_ratio = max(component_areas, default=0) / support_area

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    hole_count = 0
    central_hole = 0.0
    if hierarchy is not None:
        height, width = binary.shape
        for index, contour in enumerate(contours):
            parent = int(hierarchy[0][index][3])
            area = abs(float(cv2.contourArea(contour)))
            if parent < 0 or area < min_area:
                continue
            hole_count += 1
            moments = cv2.moments(contour)
            if moments["m00"]:
                cx = float(moments["m10"] / moments["m00"]) / max(width, 1)
                cy = float(moments["m01"] / moments["m00"]) / max(height, 1)
                if 0.2 <= cx <= 0.8 and 0.2 <= cy <= 0.8:
                    central_hole = 1.0

    ys, xs = np.nonzero(binary)
    elongation = 1.0
    bbox_aspect = 1.0
    support_extent = 0.0
    if len(xs):
        bbox_width = int(xs.max() - xs.min() + 1)
        bbox_height = int(ys.max() - ys.min() + 1)
        bbox_aspect = max(
            bbox_width / max(bbox_height, 1),
            bbox_height / max(bbox_width, 1),
        )
        support_extent = len(xs) / max(bbox_width * bbox_height, 1)
        if len(xs) >= 3:
            points = np.stack([xs, ys], axis=1).astype(np.float64)
            covariance = np.cov(points, rowvar=False)
            eigenvalues = np.linalg.eigvalsh(covariance)
            elongation = math.sqrt(
                max(float(eigenvalues[-1]), 1e-6) / max(float(eigenvalues[0]), 1e-6)
            )
    return {
        "component_count": float(component_count),
        "largest_component_ratio": float(largest_component_ratio),
        "hole_count": float(hole_count),
        "central_hole": central_hole,
        "elongation": float(min(elongation, 50.0)),
        "bbox_aspect": float(min(bbox_aspect, 50.0)),
        "support_extent": float(support_extent),
    }


def tsa_anchor_structural_features(
    alpha,
    anchor: TSASemanticAnchor,
    *,
    support_threshold: float = 0.01,
) -> dict[str, Any]:
    """Extract the frozen TSA-v7 structural feature set."""

    import cv2
    import numpy as np

    scalar = np.clip(np.asarray(alpha, dtype=np.float32)[..., 0], 0.0, 1.0)
    frame_count, height, width = scalar.shape
    pixel_count = height * width
    minimum_area = max(4, int(round(pixel_count * 0.0002)))
    levels = (0.05, 0.20, 0.50)
    rows: list[dict[str, float]] = []
    for frame_index in range(frame_count):
        for threshold in levels:
            mask = scalar[frame_index] >= threshold
            features = _component_and_hole_features(mask, minimum_area)
            rows.append(
                {
                    "frame_index": float(frame_index),
                    "threshold": threshold,
                    "support_fraction": float(mask.mean()),
                    **features,
                }
            )

    def values(name: str) -> np.ndarray:
        return np.asarray([row[name] for row in rows], dtype=np.float64)

    support = scalar > float(support_threshold)
    support_values = scalar[support]
    partial = (support_values >= 0.05) & (support_values <= 0.95)
    gradient_values = []
    for frame in scalar:
        gx = cv2.Sobel(frame, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(frame, cv2.CV_32F, 0, 1, ksize=3)
        gradient_values.append(float(np.mean(np.sqrt(gx * gx + gy * gy))))

    central_hole_persistence = float(np.mean(values("central_hole")))
    fragmented_frame_threshold_fraction = float(
        np.mean(values("component_count") >= 3.0)
    )
    elongation_strength = float(
        np.median(np.maximum(values("elongation"), values("bbox_aspect")))
    )
    topology_feature = {
        "none": None,
        "central_hole": central_hole_persistence,
        "fragmented_components": fragmented_frame_threshold_fraction,
        "elongated_support": _clip01((elongation_strength - 1.0) / 2.0),
    }[anchor.topology_check]

    return {
        "anchor_schema_version": ANCHOR_SCHEMA_VERSION,
        "topology_check": anchor.topology_check,
        "topology_evidence_strength": topology_feature,
        "central_hole_persistence": central_hole_persistence,
        "hole_count_median": float(np.median(values("hole_count"))),
        "component_count_median": float(np.median(values("component_count"))),
        "fragmented_frame_threshold_fraction": (fragmented_frame_threshold_fraction),
        "largest_component_ratio_median": float(
            np.median(values("largest_component_ratio"))
        ),
        "elongation_median": float(np.median(values("elongation"))),
        "bbox_aspect_median": float(np.median(values("bbox_aspect"))),
        "support_extent_median": float(np.median(values("support_extent"))),
        "support_fraction": float(support.mean()),
        "partial_alpha_fraction_in_support": (
            float(partial.mean()) if support_values.size else 0.0
        ),
        "alpha_mean_in_support": (
            float(support_values.mean()) if support_values.size else 0.0
        ),
        "alpha_std_in_support": (
            float(support_values.std()) if support_values.size else 0.0
        ),
        "alpha_gradient_mean": float(np.mean(gradient_values)),
        "frame_count": frame_count,
        "thresholds": list(levels),
        "minimum_component_or_hole_area_px": minimum_area,
    }
