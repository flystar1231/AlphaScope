#!/usr/bin/env python3
"""Download or check AlphaScope metric model weights."""

from __future__ import annotations

import argparse
import http.client
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from metric.models.model_registry import (
    GROUPS,
    MODEL_SPECS,
    MODELS_ROOT,
    ModelSpec,
    file_integrity_issue,
)


CHUNK_SIZE = 8 * 1024 * 1024


class PermanentRedirectHandler(urllib.request.HTTPRedirectHandler):
    def http_error_308(self, req, fp, code, msg, headers):
        new_url = headers.get("location")
        if new_url is None:
            raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)
        new_url = urllib.parse.urljoin(req.full_url, new_url)
        new_headers = {
            key: value for key, value in req.headers.items() if key.lower() != "host"
        }
        redirected = urllib.request.Request(
            new_url, headers=new_headers, method=req.get_method()
        )
        return self.parent.open(redirected)


URL_OPENER = urllib.request.build_opener(PermanentRedirectHandler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "selection",
        nargs="*",
        help="Model keys or groups. Available groups: vlm, vbench, all.",
    )
    parser.add_argument(
        "--root", type=Path, default=MODELS_ROOT, help="Model root directory."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download the default full benchmark model set.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check whether selected models are available.",
    )
    parser.add_argument(
        "--list", action="store_true", help="List known models and groups."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print files that would be downloaded."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist.",
    )
    parser.add_argument(
        "--retries", type=int, default=5, help="Download retry count per file."
    )
    parser.add_argument(
        "--retry-sleep",
        type=float,
        default=10.0,
        help="Seconds to wait between retries.",
    )
    return parser.parse_args()


def expand_selection(selection: list[str], include_all: bool) -> list[str]:
    tokens = ["all"] if include_all else selection
    keys: list[str] = []
    for token in tokens:
        if token in GROUPS:
            keys.extend(GROUPS[token])
        elif token in MODEL_SPECS:
            keys.append(token)
        else:
            valid = ", ".join(sorted(set(MODEL_SPECS) | set(GROUPS)))
            raise SystemExit(f"Unknown model/group '{token}'. Valid values: {valid}")
    seen: set[str] = set()
    ordered: list[str] = []
    for key in keys:
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def list_models() -> None:
    print("Groups:")
    for group, keys in sorted(GROUPS.items()):
        print(f"  {group}: {', '.join(keys)}")
    print("\nModels:")
    for key, spec in MODEL_SPECS.items():
        metrics = ", ".join(spec.metrics)
        required = "default" if spec.required_for_full_benchmark else "optional"
        print(f"  {key}: {spec.name} [{required}]")
        print(f"    metrics: {metrics}")
        print(f"    local_dir: {spec.local_dir}")
        print(f"    size: {spec.size_note}")
        if spec.notes:
            print(f"    notes: {spec.notes}")


def check_model(spec: ModelSpec, root: Path) -> bool:
    missing = []
    for remote in spec.files:
        path = root / remote.relative_path
        issue = file_integrity_issue(path, remote.min_bytes)
        if issue is not None:
            missing.append(issue)
    if missing:
        print(f"[missing] {spec.key}: {spec.name}", flush=True)
        for item in missing:
            print(f"  - {item}", flush=True)
        return False
    print(f"[ok] {spec.key}: {spec.name}", flush=True)
    return True


def download_file(
    url: str,
    target: Path,
    min_bytes: int,
    force: bool,
    retries: int,
    retry_sleep: float,
) -> None:
    existing_issue = (
        file_integrity_issue(target, min_bytes) if target.exists() else None
    )
    if target.exists() and existing_issue is None and not force:
        print(f"[skip] {target}", flush=True)
        return
    if target.exists() and existing_issue is not None and not force:
        print(f"[refresh] {target}: {existing_issue}", flush=True)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp")

    print(f"[download] {url}", flush=True)
    print(f"           -> {target}", flush=True)
    started = time.time()
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        existing = 0 if force else (tmp_path.stat().st_size if tmp_path.exists() else 0)
        headers = {"User-Agent": "alphascope-model-downloader/1.0"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        request = urllib.request.Request(url, headers=headers)

        try:
            with URL_OPENER.open(request, timeout=60) as response:
                status = getattr(response, "status", None)
                append = existing > 0 and status == 206
                if existing and not append:
                    existing = 0
                mode = "ab" if append else "wb"
                total_header = int(response.headers.get("Content-Length") or 0)
                total = (
                    existing + total_header if append and total_header else total_header
                )
                downloaded = existing
                with tmp_path.open(mode) as handle:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            percent = downloaded / total * 100.0
                            print(
                                f"\r           {downloaded / 1024**2:.1f}/{total / 1024**2:.1f} MB ({percent:.1f}%)",
                                end="",
                                flush=True,
                            )
                        else:
                            print(
                                f"\r           {downloaded / 1024**2:.1f} MB",
                                end="",
                                flush=True,
                            )
                print(flush=True)
            break
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            last_error = exc
            print(
                f"\n[retry] attempt {attempt}/{retries + 1} failed: {exc}", flush=True
            )
            if attempt <= retries:
                time.sleep(retry_sleep)
    else:
        raise RuntimeError(f"failed to download {url}: {last_error}") from last_error

    downloaded = tmp_path.stat().st_size
    issue = file_integrity_issue(tmp_path, min_bytes)
    if issue is not None:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded file failed validation: {issue}")
    tmp_path.replace(target)
    elapsed = max(time.time() - started, 1e-6)
    print(
        f"[done] {target} ({downloaded / 1024**2:.1f} MB, {downloaded / 1024**2 / elapsed:.1f} MB/s)",
        flush=True,
    )


def download_model(
    spec: ModelSpec,
    root: Path,
    force: bool,
    dry_run: bool,
    retries: int,
    retry_sleep: float,
) -> None:
    print(f"\n== {spec.key}: {spec.name} ==", flush=True)
    print(f"metrics: {', '.join(spec.metrics)}", flush=True)
    print(f"size: {spec.size_note}", flush=True)
    for remote in spec.files:
        target = root / remote.relative_path
        if dry_run:
            print(f"[would download] {remote.url}", flush=True)
            print(f"                 -> {target}", flush=True)
            continue
        download_file(
            remote.url,
            target,
            remote.min_bytes,
            force=force,
            retries=retries,
            retry_sleep=retry_sleep,
        )


def main() -> int:
    args = parse_args()
    root = args.root.resolve()

    if args.list:
        list_models()
        return 0

    selection = args.selection
    if args.check and not selection and not args.all:
        keys = list(MODEL_SPECS)
    else:
        if not selection and not args.all:
            raise SystemExit(
                "No model/group selected. Use --list, --check, --all, or pass a group such as detection."
            )
        keys = expand_selection(selection, include_all=args.all)

    if args.check:
        ok = True
        for key in keys:
            ok = check_model(MODEL_SPECS[key], root) and ok
        return 0 if ok else 1

    print(f"Model root: {root}", flush=True)
    for key in keys:
        download_model(
            MODEL_SPECS[key],
            root,
            force=args.force,
            dry_run=args.dry_run,
            retries=args.retries,
            retry_sleep=args.retry_sleep,
        )
    if args.dry_run:
        return 0

    print("\nChecking downloaded files...", flush=True)
    ok = True
    for key in keys:
        ok = check_model(MODEL_SPECS[key], root) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
