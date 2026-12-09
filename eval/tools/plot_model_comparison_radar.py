#!/usr/bin/env python3
"""Draw a radar chart for an AlphaVBench model-comparison CSV."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape


EXCLUDED_COLUMNS = {"metric", "direction", "sample_count", "best_model", "best_value"}

COLORS = {
    "LayerFlow": "#3A8BC2",
    "LD_AD_720": "#F2CC5C",
    "TransPixeler_2s_720": "#8BC34A",
    "WanAlpha_2s_720": "#8B5A83",
}


@dataclass(frozen=True)
class RadarData:
    metrics: list[str]
    models: list[str]
    raw_values: dict[str, list[float]]
    normalized_values: dict[str, list[float]]


def load_radar_data(csv_path: Path) -> RadarData:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"{csv_path} has no metric rows")

    fieldnames = rows[0].keys()
    models = [name for name in fieldnames if name not in EXCLUDED_COLUMNS]
    if not models:
        raise ValueError(f"{csv_path} has no model columns")

    metrics: list[str] = []
    raw_values = {model: [] for model in models}
    normalized_values = {model: [] for model in models}

    for row in rows:
        if row.get("direction") != "higher_is_better":
            metric = row.get("metric", "<unknown>")
            raise ValueError(f"{metric} is not higher_is_better")

        metric = row["metric"]
        values = [float(row[model]) for model in models]
        best = max(values)
        if best <= 0:
            normalized = [0.0 for _ in values]
        else:
            normalized = [value / best for value in values]

        metrics.append(metric)
        for model, raw, norm in zip(models, values, normalized):
            raw_values[model].append(raw)
            normalized_values[model].append(norm)

    return RadarData(metrics, models, raw_values, normalized_values)


def polar_points(
    values: list[float], *, center_x: float, center_y: float, radius: float
) -> list[tuple[float, float]]:
    count = len(values)
    points: list[tuple[float, float]] = []
    for index, value in enumerate(values):
        angle = -math.pi / 2 + index * 2 * math.pi / count
        length = radius * max(0.0, min(1.0, value))
        points.append(
            (center_x + length * math.cos(angle), center_y + length * math.sin(angle))
        )
    return points


def point_attr(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def split_label(label: str) -> list[str]:
    if len(label) <= 15:
        return [label]
    words = label.split()
    if len(words) > 1:
        lines: list[str] = []
        line = words[0]
        for word in words[1:]:
            if len(line) + 1 + len(word) <= 15:
                line = f"{line} {word}"
            else:
                lines.append(line)
                line = word
        lines.append(line)
        return lines
    return [label]


def write_svg(data: RadarData, output_path: Path, title: str, source_name: str) -> None:
    width = 1450
    height = 1320
    center_x = width / 2
    center_y = 625
    radius = 385
    label_radius = 470
    grid_levels = [0.25, 0.50, 0.75, 1.00]
    axis_color = "#E4EAF2"
    text_color = "#111827"
    muted_color = "#667085"
    count = len(data.metrics)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">'
        ),
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        (
            f'<text x="{width / 2:.0f}" y="56" text-anchor="middle" '
            'font-family="Inter, Arial, sans-serif" font-size="34" font-weight="700" '
            f'fill="{text_color}">{escape(title)}</text>'
        ),
        (
            f'<text x="{width / 2:.0f}" y="94" text-anchor="middle" '
            'font-family="Inter, Arial, sans-serif" font-size="18" '
            f'fill="{muted_color}">{count} metrics, normalized per metric; the best model on each axis equals 1.0</text>'
        ),
    ]

    outer_points = polar_points(
        [1.0] * count, center_x=center_x, center_y=center_y, radius=radius
    )
    for level in grid_levels:
        parts.append(
            f'<circle cx="{center_x:.2f}" cy="{center_y:.2f}" r="{radius * level:.2f}" '
            f'fill="none" stroke="{axis_color}" stroke-width="1.2"/>'
        )

    for x, y in outer_points:
        parts.append(
            f'<line x1="{center_x:.2f}" y1="{center_y:.2f}" x2="{x:.2f}" y2="{y:.2f}" '
            f'stroke="{axis_color}" stroke-width="1.0"/>'
        )

    for index, metric in enumerate(data.metrics):
        angle = -math.pi / 2 + index * 2 * math.pi / count
        x = center_x + label_radius * math.cos(angle)
        y = center_y + label_radius * math.sin(angle)
        if math.cos(angle) > 0.22:
            anchor = "start"
        elif math.cos(angle) < -0.22:
            anchor = "end"
        else:
            anchor = "middle"
        lines = split_label(metric)
        start_y = y - (len(lines) - 1) * 11
        parts.append(
            f'<text x="{x:.2f}" y="{start_y:.2f}" text-anchor="{anchor}" '
            f'font-family="Inter, Arial, sans-serif" font-size="19" font-weight="500" fill="{text_color}">'
        )
        for line_index, line in enumerate(lines):
            dy = 0 if line_index == 0 else 22
            parts.append(f'<tspan x="{x:.2f}" dy="{dy}">{escape(line)}</tspan>')
        parts.append("</text>")

    fill_models = sorted(
        data.models, key=lambda model: sum(data.normalized_values[model]), reverse=True
    )
    for model in fill_models:
        color = COLORS.get(model, "#0F172A")
        points = polar_points(
            data.normalized_values[model],
            center_x=center_x,
            center_y=center_y,
            radius=radius,
        )
        parts.append(
            f'<polygon points="{point_attr(points)}" fill="{color}" fill-opacity="0.065" stroke="none"/>'
        )

    for level in grid_levels:
        parts.append(
            f'<circle cx="{center_x:.2f}" cy="{center_y:.2f}" r="{radius * level:.2f}" '
            f'fill="none" stroke="{axis_color}" stroke-width="1.0" stroke-opacity="0.72"/>'
        )
    for x, y in outer_points:
        parts.append(
            f'<line x1="{center_x:.2f}" y1="{center_y:.2f}" x2="{x:.2f}" y2="{y:.2f}" '
            f'stroke="{axis_color}" stroke-width="0.9" stroke-opacity="0.72"/>'
        )

    for model in data.models:
        color = COLORS.get(model, "#0F172A")
        points = polar_points(
            data.normalized_values[model],
            center_x=center_x,
            center_y=center_y,
            radius=radius,
        )
        closed_points = points + points[:1]
        parts.append(
            f'<polyline points="{point_attr(closed_points)}" fill="none" stroke="{color}" '
            'stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for x, y in points:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{color}" stroke="#FFFFFF" stroke-width="1.8"/>'
            )

    legend_x = 205
    legend_y = 1176
    legend_width = 1040
    legend_height = 72
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="{legend_width}" height="{legend_height}" '
        'fill="#FFFFFF" stroke="#DADDE3" stroke-width="1.2"/>'
    )
    cursor_x = legend_x + 42
    for index, model in enumerate(data.models):
        y = legend_y + 37
        color = COLORS.get(model, "#0F172A")
        item_width = [185, 195, 310, 260][index] if index < 4 else 230
        parts.append(f'<circle cx="{cursor_x + 13}" cy="{y}" r="12" fill="{color}"/>')
        parts.append(
            f'<text x="{cursor_x + 34}" y="{y + 8}" font-family="Inter, Arial, sans-serif" '
            f'font-size="20" fill="#2F3033">{escape(model)}</text>'
        )
        cursor_x += item_width

    parts.append(
        f'<text x="{width / 2:.0f}" y="1284" text-anchor="middle" font-family="Inter, Arial, sans-serif" '
        f'font-size="15" fill="{muted_color}">Source: {escape(source_name)}</text>'
    )
    parts.append("</svg>")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_png(data: RadarData, output_path: Path, title: str, source_name: str) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError("Pillow is required for PNG output") from exc

    width = 1450
    height = 1320
    scale = 2
    image = Image.new("RGBA", (width * scale, height * scale), "#FFFFFF")
    draw = ImageDraw.Draw(image, "RGBA")

    def s(value: float) -> int:
        return int(round(value * scale))

    def sp(point: tuple[float, float]) -> tuple[int, int]:
        return s(point[0]), s(point[1])

    def rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
        value = hex_color.lstrip("#")
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), alpha

    def font(size: int, bold: bool = False) -> object:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
        for candidate in candidates:
            path = Path(candidate)
            if path.exists():
                return ImageFont.truetype(str(path), s(size))
        return ImageFont.load_default()

    def text_size(text: str, active_font: object) -> tuple[int, int]:
        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox((0, 0), text, font=active_font)
            return bbox[2] - bbox[0], bbox[3] - bbox[1]
        return draw.textsize(text, font=active_font)

    def text_center(
        x: float, y: float, text: str, active_font: object, fill: str
    ) -> None:
        tw, th = text_size(text, active_font)
        draw.text(
            (s(x) - tw // 2, s(y) - th // 2), text, font=active_font, fill=rgba(fill)
        )

    center_x = width / 2
    center_y = 625
    radius = 385
    label_radius = 470
    axis_color = "#E4EAF2"
    text_color = "#111827"
    muted_color = "#667085"
    grid_levels = [0.25, 0.50, 0.75, 1.00]
    count = len(data.metrics)

    text_center(width / 2, 51, title, font(34, bold=True), text_color)
    text_center(
        width / 2,
        90,
        f"{count} metrics, normalized per metric; the best model on each axis equals 1.0",
        font(18),
        muted_color,
    )

    outer_points = polar_points(
        [1.0] * count, center_x=center_x, center_y=center_y, radius=radius
    )
    for level in grid_levels:
        ring_radius = radius * level
        draw.ellipse(
            (
                s(center_x - ring_radius),
                s(center_y - ring_radius),
                s(center_x + ring_radius),
                s(center_y + ring_radius),
            ),
            outline=rgba(axis_color),
            width=s(1.2),
        )

    for x, y in outer_points:
        draw.line(
            (s(center_x), s(center_y), s(x), s(y)), fill=rgba(axis_color), width=s(1.0)
        )

    metric_font = font(19)
    for index, metric in enumerate(data.metrics):
        angle = -math.pi / 2 + index * 2 * math.pi / count
        x = center_x + label_radius * math.cos(angle)
        y = center_y + label_radius * math.sin(angle)
        lines = split_label(metric)
        line_height = 23
        y0 = y - (len(lines) - 1) * line_height / 2
        for line_index, line in enumerate(lines):
            tw, _ = text_size(line, metric_font)
            if math.cos(angle) > 0.22:
                tx = s(x)
            elif math.cos(angle) < -0.22:
                tx = s(x) - tw
            else:
                tx = s(x) - tw // 2
            draw.text(
                (tx, s(y0 + line_index * line_height)),
                line,
                font=metric_font,
                fill=rgba(text_color),
            )

    fill_models = sorted(
        data.models, key=lambda model: sum(data.normalized_values[model]), reverse=True
    )
    for model in fill_models:
        color = COLORS.get(model, "#0F172A")
        points = polar_points(
            data.normalized_values[model],
            center_x=center_x,
            center_y=center_y,
            radius=radius,
        )
        scaled_points = [sp(point) for point in points]
        draw.polygon(scaled_points, fill=rgba(color, 17))

    for level in grid_levels:
        ring_radius = radius * level
        draw.ellipse(
            (
                s(center_x - ring_radius),
                s(center_y - ring_radius),
                s(center_x + ring_radius),
                s(center_y + ring_radius),
            ),
            outline=rgba(axis_color, 184),
            width=s(1.0),
        )
    for x, y in outer_points:
        draw.line(
            (s(center_x), s(center_y), s(x), s(y)),
            fill=rgba(axis_color, 184),
            width=s(0.9),
        )

    for model in data.models:
        color = COLORS.get(model, "#0F172A")
        points = polar_points(
            data.normalized_values[model],
            center_x=center_x,
            center_y=center_y,
            radius=radius,
        )
        scaled_points = [sp(point) for point in points]
        draw.line(
            scaled_points + scaled_points[:1],
            fill=rgba(color),
            width=s(3.2),
            joint="curve",
        )
        for x, y in scaled_points:
            draw.ellipse(
                (x - s(4.5), y - s(4.5), x + s(4.5), y + s(4.5)),
                fill=rgba(color),
                outline=rgba("#FFFFFF"),
                width=s(1.8),
            )

    legend_x = 205
    legend_y = 1176
    legend_width = 1040
    legend_height = 72
    draw.rectangle(
        (
            s(legend_x),
            s(legend_y),
            s(legend_x + legend_width),
            s(legend_y + legend_height),
        ),
        fill=rgba("#FFFFFF"),
        outline=rgba("#DADDE3"),
        width=s(1.2),
    )
    legend_font = font(20)
    cursor_x = legend_x + 42
    for index, model in enumerate(data.models):
        y = legend_y + 37
        color = COLORS.get(model, "#0F172A")
        item_width = [185, 195, 310, 260][index] if index < 4 else 230
        draw.ellipse(
            (s(cursor_x + 1), s(y - 12), s(cursor_x + 25), s(y + 12)), fill=rgba(color)
        )
        draw.text(
            (s(cursor_x + 34), s(y - 12)), model, font=legend_font, fill=rgba("#2F3033")
        )
        cursor_x += item_width

    text_center(width / 2, 1281, f"Source: {source_name}", font(15), muted_color)

    image = image.resize(
        (width, height),
        Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, quality=95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Model-comparison CSV path.")
    parser.add_argument("--svg", type=Path, help="Output SVG path.")
    parser.add_argument("--png", type=Path, help="Output PNG path. Requires Pillow.")
    parser.add_argument("--title", default="AlphaVBench v1.1.4 Model Comparison Radar")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path
    data = load_radar_data(csv_path)
    svg_path = args.svg or csv_path.with_name(f"{csv_path.stem}_radar.svg")
    png_path = args.png or csv_path.with_name(f"{csv_path.stem}_radar.png")

    write_svg(data, svg_path, args.title, csv_path.name)
    try:
        write_png(data, png_path, args.title, csv_path.name)
    except RuntimeError as exc:
        print(f"Skipped PNG: {exc}")
        print(f"Wrote {svg_path}")
    else:
        print(f"Wrote {svg_path}")
        print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
