#!/usr/bin/env python3
"""Build an Alpha-selected boundary-view audit for static-image BHI transfer.

The audit deliberately selects *prompts* by cross-model score spread, while the
boundary crop inside every image is selected from Alpha geometry only.  It is a
diagnostic extremes-and-controls page, not a formal human-study sample.
"""

from __future__ import annotations

import csv
import html
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from metric.core.video_io import render_aware_composite
from metric.metrics.alpha_lowlevel import _gradient_boundary
from tools.run_static_image_bhi_transfer import OUTPUT_DIR as AUDIT_DIR


PER_IMAGE = AUDIT_DIR / "per_image.csv"
PROMPTS = ROOT.parent / "data/static120/prompts.csv"
MODELS = {
    "LayerDiffuse": ROOT / "media/image/LayerDiffuse",
    "AlphaVAE": ROOT / "media/image/AlphaVAE",
    "OmniAlpha": ROOT / "media/image/OmniAlpha",
}
REFERENCE_MIN_DIMENSION = 512
REFERENCE_BOUNDARY_RADIUS = 2
REFERENCE_CROP_SIZE = 96
DISPLAY_CROP_SIZE = 256
OVERVIEW_SIZE = 320


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
    ):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _select_prompts(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["status"] == "ok" and row["bhi"]:
            grouped[row["prompt_id"]].append(row)

    candidates: list[dict[str, Any]] = []
    for prompt_id, prompt_rows in grouped.items():
        if {row["model"] for row in prompt_rows} != set(MODELS):
            continue
        values = {row["model"]: float(row["bhi"]) for row in prompt_rows}
        candidates.append(
            {
                "prompt_id": prompt_id,
                "prompt": prompt_rows[0]["prompt"],
                "category": prompt_rows[0]["category"],
                "subcategory": prompt_rows[0]["subcategory"],
                "spread": max(values.values()) - min(values.values()),
                "scores": values,
            }
        )

    selected: list[dict[str, Any]] = []
    categories = sorted({row["category"] for row in candidates})
    for category in categories:
        category_rows = sorted(
            (row for row in candidates if row["category"] == category),
            key=lambda row: (-row["spread"], row["prompt_id"]),
        )
        for rank, row in enumerate(category_rows[:3], start=1):
            selected.append({**row, "selection_stratum": f"largest_spread_{rank}"})
        controls = sorted(
            category_rows[3:], key=lambda row: (row["spread"], row["prompt_id"])
        )[:2]
        for rank, row in enumerate(controls, start=1):
            selected.append({**row, "selection_stratum": f"smallest_spread_{rank}"})
    return sorted(selected, key=lambda row: (row["category"], row["selection_stratum"]))


def _alpha_selected_crop(
    alpha: np.ndarray, boundary_radius: int
) -> tuple[tuple[int, int, int, int], str]:
    """Select a fixed crop using only BHI-evaluable Alpha geometry."""

    import cv2
    from scipy.ndimage import distance_transform_edt

    height, width = alpha.shape
    scale = min(height, width) / REFERENCE_MIN_DIMENSION
    crop_size = min(max(24, round(REFERENCE_CROP_SIZE * scale)), height, width)
    boundary = _gradient_boundary(alpha, 0.05, radius=boundary_radius)
    soft = boundary & (alpha > 0.05) & (alpha < 0.95)
    anchor = alpha >= 0.90
    selection = soft
    basis = "soft_alpha_boundary"
    if anchor.any():
        max_reference_distance = max(3, round(min(height, width) * 0.025))
        anchor_distance = distance_transform_edt(~anchor)
        evaluable = soft & (anchor_distance <= max_reference_distance)
        if evaluable.any():
            selection = evaluable
            basis = "bhi_evaluable_alpha_boundary"

    if not selection.any():
        selection = boundary
        basis = "alpha_support_boundary_fallback"
    if not selection.any():
        return (0, 0, crop_size, crop_size), "top_left_fallback"

    density = cv2.boxFilter(
        selection.astype(np.float32),
        ddepth=-1,
        ksize=(crop_size, crop_size),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    _, _, _, max_location = cv2.minMaxLoc(density)
    center_x, center_y = max_location
    x0 = min(max(center_x - crop_size // 2, 0), width - crop_size)
    y0 = min(max(center_y - crop_size // 2, 0), height - crop_size)
    return (x0, y0, x0 + crop_size, y0 + crop_size), basis


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _label(canvas: Image.Image, text: str, xy: tuple[int, int]) -> None:
    draw = ImageDraw.Draw(canvas)
    font = _font(18)
    x, y = xy
    box = draw.textbbox((x, y), text, font=font)
    draw.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), fill=(8, 12, 20))
    draw.text((x, y), text, font=font, fill=(242, 245, 249))


def _make_panel(image_path: Path, output_path: Path) -> dict[str, Any]:
    with Image.open(image_path) as source:
        rgba = np.asarray(source.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[..., :3]
    alpha = rgba[..., 3:4]
    height, width = alpha.shape[:2]
    radius = max(1, round(REFERENCE_BOUNDARY_RADIUS * min(height, width) / 512))
    crop, crop_basis = _alpha_selected_crop(alpha[..., 0], radius)

    split_background = np.empty((height, width, 3), dtype=np.float32)
    split_background[:, : width // 2] = 0.14
    split_background[:, width // 2 :] = 0.86
    overview = render_aware_composite(rgb, alpha, split_background)
    black = render_aware_composite(
        rgb, alpha, np.asarray([0.14, 0.14, 0.14], dtype=np.float32)
    )
    white = render_aware_composite(
        rgb, alpha, np.asarray([0.86, 0.86, 0.86], dtype=np.float32)
    )
    alpha_rgb = np.repeat(alpha, 3, axis=-1)

    x0, y0, x1, y1 = crop
    overview_image = Image.fromarray(_to_uint8(overview), mode="RGB")
    overview_draw = ImageDraw.Draw(overview_image)
    overview_draw.rectangle(
        (x0, y0, x1 - 1, y1 - 1), outline=(255, 211, 59), width=max(2, radius)
    )
    overview_image.thumbnail((OVERVIEW_SIZE, OVERVIEW_SIZE), Image.Resampling.LANCZOS)

    crop_images: list[Image.Image] = []
    for array in (black, white, alpha_rgb):
        crop_image = Image.fromarray(_to_uint8(array), mode="RGB").crop(crop)
        crop_images.append(
            crop_image.resize(
                (DISPLAY_CROP_SIZE, DISPLAY_CROP_SIZE), Image.Resampling.NEAREST
            )
        )

    margin = 18
    label_height = 34
    panel_width = OVERVIEW_SIZE + 3 * DISPLAY_CROP_SIZE + 5 * margin
    panel_height = max(
        OVERVIEW_SIZE + 2 * margin, DISPLAY_CROP_SIZE + label_height + 2 * margin
    )
    canvas = Image.new("RGB", (panel_width, panel_height), (17, 24, 39))
    canvas.paste(overview_image, (margin, (panel_height - overview_image.height) // 2))
    _label(canvas, "overview", (margin + 8, 12))
    labels = ("same crop / dark", "same crop / light", "same crop / Alpha")
    start_x = OVERVIEW_SIZE + 2 * margin
    for index, (crop_image, label) in enumerate(zip(crop_images, labels, strict=True)):
        x = start_x + index * (DISPLAY_CROP_SIZE + margin)
        canvas.paste(crop_image, (x, margin + label_height))
        _label(canvas, label, (x + 6, margin))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, optimize=True)
    return {
        "crop_x0": x0,
        "crop_y0": y0,
        "crop_x1": x1,
        "crop_y1": y1,
        "crop_basis": crop_basis,
        "boundary_radius_px": radius,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _build_html(
    selected: list[dict[str, Any]], panel_rows: list[dict[str, Any]]
) -> str:
    panels = {(row["prompt_id"], row["model"]): row for row in panel_rows}
    body: list[str] = []
    for prompt in selected:
        cells: list[str] = []
        for model in MODELS:
            panel = panels[(prompt["prompt_id"], model)]
            cells.append(
                f"""<td><strong>{html.escape(model)}</strong> · BHI {prompt["scores"][model]:.3f}
<img src=\"{html.escape(panel["panel_url"])}\" loading=\"lazy\">
<small>{html.escape(panel["crop_basis"])}; crop ({panel["crop_x0"]}, {panel["crop_y0"]})–({panel["crop_x1"]}, {panel["crop_y1"]})</small></td>"""
            )
        body.append(
            f"""<tr><th>{html.escape(prompt["prompt_id"])}<br><span>{html.escape(prompt["selection_stratum"])}; spread {prompt["spread"]:.3f}</span><br><small>{html.escape(prompt["prompt"])}</small></th>{"".join(cells)}</tr>"""
        )
    return f"""<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>BHI boundary comparisons</title>
<style>body{{font-family:system-ui,sans-serif;background:#0b1220;color:#e5e7eb;margin:20px}}p{{max-width:1100px;line-height:1.6;color:#b8c3d4}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{border:1px solid #334155;padding:10px;vertical-align:top}}th{{width:220px;background:#111827;text-align:left}}th span,small{{color:#94a3b8;font-weight:400}}td img{{display:block;width:100%;min-width:420px;margin:8px 0;border:1px solid #475569}}</style></head><body>
<h1>Boundary halos in generated images</h1>
<p>These examples illustrate large score gaps and near ties. The blind study used a separate sample.
We select each crop by the density of eligible alpha edges alone. Compare the same edge over dark
and light backgrounds alongside the alpha matte. Look for dark, bright or colored fringes.</p>
<table><thead><tr><th>Prompt / Stratum</th>{"".join(f"<th>{html.escape(model)}</th>" for model in MODELS)}</tr></thead><tbody>{"".join(body)}</tbody></table>
</body></html>"""


def main() -> None:
    if not PER_IMAGE.is_file():
        raise FileNotFoundError(
            f"Run `python tools/run_static_image_bhi_transfer.py` first: {PER_IMAGE}"
        )
    rows = _read_csv(PER_IMAGE)
    selected = _select_prompts(rows)
    panel_rows: list[dict[str, Any]] = []
    for prompt in selected:
        prompt_id = prompt["prompt_id"]
        for model, model_root in MODELS.items():
            relative_panel = Path("media/boundary_views") / f"{prompt_id}_{model}.png"
            diagnostics = _make_panel(
                model_root / f"{prompt_id}.png", AUDIT_DIR / relative_panel
            )
            panel_rows.append(
                {
                    "prompt_id": prompt_id,
                    "category": prompt["category"],
                    "selection_stratum": prompt["selection_stratum"],
                    "score_spread": prompt["spread"],
                    "model": model,
                    "bhi": prompt["scores"][model],
                    "panel_url": relative_panel.as_posix(),
                    **diagnostics,
                }
            )
    _write_csv(AUDIT_DIR / "natural_alignment_subset.csv", panel_rows)
    (AUDIT_DIR / "natural_alignment.html").write_text(
        _build_html(selected, panel_rows), encoding="utf-8"
    )
    metadata = {
        "purpose": "diagnostic_extremes_and_close_score_controls",
        "formal_human_sample": False,
        "selection": "per category: three largest common-evaluable score spreads plus two smallest remaining spreads",
        "crop_selection": "Alpha-only BHI-evaluable boundary density; independent of RGB error and score",
        "prompt_count": len(selected),
        "panel_count": len(panel_rows),
        "prompt_ids": [row["prompt_id"] for row in selected],
        "prompt_catalog": str(PROMPTS.relative_to(ROOT.parent)),
    }
    (AUDIT_DIR / "natural_alignment_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"wrote {AUDIT_DIR / 'natural_alignment.html'}")


if __name__ == "__main__":
    main()
