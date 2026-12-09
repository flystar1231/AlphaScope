from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image


@dataclass(frozen=True)
class PromptRecord:
    index: int
    prompt_id: str
    prompt: str
    metadata: dict[str, str]


def read_prompt_csv(path: Path) -> list[PromptRecord]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"prompt_id", "prompt"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        records: list[PromptRecord] = []
        seen: set[str] = set()
        for index, row in enumerate(reader):
            clean = {key: value.strip() if isinstance(value, str) else value for key, value in row.items()}
            prompt_id = clean.get("prompt_id", "")
            prompt = clean.get("prompt", "")
            if not prompt_id or not prompt:
                raise ValueError(f"Invalid CSV row {index + 2}: empty prompt_id or prompt")
            if prompt_id in seen:
                raise ValueError(f"Duplicate prompt_id: {prompt_id}")
            seen.add(prompt_id)
            records.append(PromptRecord(index=index, prompt_id=prompt_id, prompt=prompt, metadata=clean))
    return records


def select_records(
    records: list[PromptRecord],
    *,
    start_index: int = 0,
    limit: int | None = None,
) -> list[PromptRecord]:
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    selected = records[start_index:]
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        selected = selected[:limit]
    return selected


def output_paths(output_dir: Path, prompt_id: str) -> tuple[Path, Path]:
    return output_dir / f"{prompt_id}.png", output_dir / f"{prompt_id}.json"


def valid_rgba_png(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            image.load()
            return image.format == "PNG" and image.mode == "RGBA" and image.size[0] > 0 and image.size[1] > 0
    except Exception:
        return False


def write_result(
    *,
    image: Image.Image,
    output_dir: Path,
    record: PromptRecord,
    model_name: str,
    elapsed_seconds: float,
    generation: dict[str, Any],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path, json_path = output_paths(output_dir, record.prompt_id)
    tmp_png = png_path.with_suffix(".png.tmp")
    tmp_json = json_path.with_suffix(".json.tmp")

    if image.mode != "RGBA":
        raise ValueError(
            f"{model_name} returned {image.mode}, not native RGBA; refusing to synthesize an opaque alpha channel"
        )
    rgba = image
    rgba.save(tmp_png, format="PNG")
    os.replace(tmp_png, png_path)

    payload = {
        "prompt_id": record.prompt_id,
        "prompt_index": record.index,
        "prompt": record.prompt,
        "model": model_name,
        "output": str(png_path),
        "width": rgba.width,
        "height": rgba.height,
        "mode": rgba.mode,
        "elapsed_seconds": elapsed_seconds,
        "generation": generation,
        "prompt_metadata": record.metadata,
        "completed_at_unix": time.time(),
    }
    with tmp_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_json, json_path)
    return png_path, json_path


def append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def require_paths(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required model assets:\n" + "\n".join(missing))
