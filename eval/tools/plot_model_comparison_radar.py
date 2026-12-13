#!/usr/bin/env python3
"""Plot the AlphaScope leaderboards or a single model comparison."""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("ATC_interior", "ATC_boundary", "BHI", "TSA", "DASC")
LABELS = ("ATC-I", "ATC-B", "BHI", "TSA", "DASC")
LABEL_POSITIONS = ((0, 1.142), (1.222, .356), (.68, -.952), (-.68, -.952), (-1.222, .356))
ANGLES = np.pi / 2 - np.arange(len(METRICS)) * 2 * np.pi / len(METRICS)
AXES = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
INK = "#172f4c"
STYLES = {
    "LayerFlow": ("#1566cc", "o", 6.8),
    "TransPixeler": ("#ce5c24", "s", 6.1),
    "Wan-Alpha": ("#008774", "D", 5.8),
}


def load_radar_data(path):
    """Read actual scores on [0, 1] so the axes are comparable across suites."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        # Only the columns between the sample counts and the winner are models.
        for field in ("individual_ok_counts", "common_prompt_count", "sample_count"):
            if field in fields:
                break
        else:
            raise ValueError(f"{path}: expected a leaderboard or model comparison")
        stop = fields.index("best_model") if "best_model" in fields else len(fields)
        models = fields[fields.index(field) + 1:stop]
        if not models or "metric" not in fields:
            raise ValueError(f"{path}: missing metric or model columns")
        rows = {}
        for row in reader:
            metric = row["metric"]
            if metric not in METRICS:
                continue
            if metric in rows or row.get("direction", "higher_is_better") != "higher_is_better":
                raise ValueError(f"{path}: duplicate or incompatible metric {metric}")
            rows[metric] = row

    missing = set(METRICS) - rows.keys()
    if missing:
        raise ValueError(f"{path}: missing {', '.join(sorted(missing))}")
    scores = {}
    for model in models:
        values = np.array([float(rows[m][model]) for m in METRICS])
        if not np.all((0 <= values) & (values <= 1)):
            raise ValueError(f"{path}: expected scores between 0 and 1 for {model}")
        scores[model] = values
    return scores


def closed(points):
    return np.vstack((points, points[0]))


def draw_panel(ax, title, scores, styles, bold):
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.095, 1.58), aspect="equal")
    ax.axis("off")
    text_style = dict(fontproperties=bold, color=INK, ha="center", va="center")
    ax.text(0, 1.418, title, fontsize=15.5, **text_style)
    for i, radius in enumerate((1, .75, .5, .25)):
        ax.fill(*closed(radius * AXES).T, facecolor="#f2f6fb" if i % 2 == 0 else "white",
                edgecolor="#bccddd", linewidth=.78)
    for (x, y), pos, label in zip(AXES, LABEL_POSITIONS, LABELS):
        ax.plot([0, x], [0, y], color="#c2d0df", linewidth=.75)
        ax.text(*pos, label, fontsize=11.7, **text_style)
    for model, (color, marker, size) in styles.items():
        points = AXES * scores[model][:, None]
        polygon = closed(points)
        ax.fill(*polygon.T, facecolor=color, alpha=.055, zorder=3)
        ax.plot(*polygon.T, color=color, lw=1.85, solid_joinstyle="round", zorder=4)
        ax.plot(*points.T, linestyle="none", color=color, marker=marker, ms=size,
                mec="white", mew=.85, zorder=5)


def render(panels, paths, font_dir, mobile=False):
    regular = FontProperties(fname=font_dir / "Rubik-Regular.ttf") if font_dir else FontProperties()
    bold = FontProperties(fname=font_dir / "Rubik-Bold.ttf") if font_dir else FontProperties(weight="bold")
    models = list(panels[0][1])
    if any(set(scores) != set(models) for _, scores in panels):
        raise ValueError("The two leaderboards must contain the same models")
    styles = {m: STYLES.get(m, (f"C{i + 3}", "^", 6.5)) for i, m in enumerate(models)}
    if len(panels) == 1:
        size, legend_y = (max(4.5, 1.5 * len(models)), 4.15), .94
        boxes = [(.02, .016, .96, .879)]
    elif mobile:
        size, legend_y = (4, 7.52), .969
        boxes = [(.018, .491, .964, .464), (.018, .009, .964, .464)]
    else:
        size, legend_y = (8.15, 4.03), .94
        boxes = [(.01, .016, .48, .879), (.51, .016, .48, .879)]

    fig = plt.figure(figsize=size, dpi=100, facecolor="white")
    for box, (title, scores) in zip(boxes, panels):
        draw_panel(fig.add_axes(box), title, scores, styles, bold)
    handles = [plt.Line2D([0], [0], color=c, marker=m, lw=1.9, ms=6.5, mec="white", mew=.7)
               for c, m, _ in styles.values()]
    compact = mobile or len(panels) == 1
    regular.set_size(9.7 if compact else 12.2)
    fig.legend(handles, models, loc="center", bbox_to_anchor=(.5, legend_y), ncol=len(models),
               frameon=False, columnspacing=1 if compact else 2.25, handlelength=1.45 if compact else 1.85,
               handletextpad=.48, prop=regular, labelcolor=INK)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"Title": panels[0][0] if len(panels) == 1 else "AlphaScope • Standard 150 and Expanded 300"}
        if path.suffix.lower() == ".png":
            meta["Software"] = "Matplotlib"
        fig.savefig(path, dpi=240, metadata=meta)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, help="Plot a single comparison or leaderboard.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for the paired charts.")
    parser.add_argument("--font-dir", type=Path, help="Directory with Rubik Regular and Bold TTF files.")
    parser.add_argument("--title", help="Single-chart title.")
    parser.add_argument("--png", type=Path, help="Single-chart PNG path.")
    parser.add_argument("--svg", type=Path, help="Single-chart SVG path.")
    args = parser.parse_args()
    if args.csv_path:
        if args.output_dir:
            parser.error("Use --png or --svg for a single chart.")
        paths = [p for p in (args.png, args.svg) if p]
        if not paths:
            paths = [args.csv_path.with_name(args.csv_path.stem + "_radar." + ext) for ext in ("png", "svg")]
        render([(args.title or "AlphaScope", load_radar_data(args.csv_path))], paths, args.font_dir)
        return

    if args.png or args.svg or args.title:
        parser.error("Supply a CSV path for --png, --svg or --title.")
    out = args.output_dir or ROOT / "docs/assets"
    panels = [
        ("Standard · 150 prompts", load_radar_data(ROOT / "results/main150/leaderboard.csv")),
        ("Expanded · 300 prompts", load_radar_data(ROOT / "results/expanded300/leaderboard.csv")),
    ]
    render(panels, [out / "alpha-scores.png"], args.font_dir)
    render(panels, [out / "alpha-scores-mobile.png"], args.font_dir, mobile=True)


if __name__ == "__main__":
    main()
