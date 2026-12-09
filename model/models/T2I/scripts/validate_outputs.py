#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image


T2I_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = T2I_ROOT.parents[2]
if str(T2I_ROOT) not in sys.path:
    sys.path.insert(0, str(T2I_ROOT))

from common.benchmark_io import output_paths, read_prompt_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate one model's AlphaVBench RGBA outputs.")
    parser.add_argument("model", choices=("LayerDiffuse", "AlphaVAE", "OmniAlpha"))
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "eval/prompt/rgba_image_transfer_v1.csv")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or PROJECT_ROOT / "model/output/native/T2I" / args.model
    records = read_prompt_csv(args.csv)
    missing: list[str] = []
    invalid: dict[str, str] = {}
    sizes: dict[str, int] = {}
    alpha_nontrivial = 0
    alpha_has_transparent = 0

    for record in records:
        png_path, json_path = output_paths(output_dir, record.prompt_id)
        if not png_path.is_file() or not json_path.is_file():
            missing.append(record.prompt_id)
            continue
        try:
            with Image.open(png_path) as image:
                image.load()
                if image.format != "PNG" or image.mode != "RGBA":
                    raise ValueError(f"expected RGBA PNG, got {image.format} {image.mode}")
                sizes[f"{image.width}x{image.height}"] = sizes.get(f"{image.width}x{image.height}", 0) + 1
                alpha_min, alpha_max = image.getchannel("A").getextrema()
                alpha_nontrivial += int(alpha_min != alpha_max)
                alpha_has_transparent += int(alpha_min < 255)
            sidecar = json.loads(json_path.read_text(encoding="utf-8"))
            if sidecar.get("prompt_id") != record.prompt_id or sidecar.get("mode") != "RGBA":
                raise ValueError("sidecar prompt_id/mode does not match")
        except Exception as error:
            invalid[record.prompt_id] = str(error)

    report = {
        "model": args.model,
        "output_dir": str(output_dir),
        "expected": len(records),
        "complete": len(records) - len(missing) - len(invalid),
        "missing": missing,
        "invalid": invalid,
        "sizes": sizes,
        "alpha_nontrivial": alpha_nontrivial,
        "alpha_has_transparent": alpha_has_transparent,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 1 if missing or invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
