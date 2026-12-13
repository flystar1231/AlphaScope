#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from huggingface_hub import get_token


def safe_error_message(error: Exception) -> str:
    """Keep expiring CAS signatures and query credentials out of persistent logs."""
    return re.sub(r"(https?://[^?\s]+)\?[^\s]+", r"\1?<redacted>", str(error))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a filtered Hugging Face snapshot without HEAD requests.")
    parser.add_argument("repo_id")
    parser.add_argument("local_dir", type=Path)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--workers", type=int, default=1, help="Download distinct files concurrently.")
    return parser.parse_args()


def matches(path: str, includes: list[str], excludes: list[str]) -> bool:
    if includes and not any(fnmatch.fnmatch(path, pattern) for pattern in includes):
        return False
    return not any(fnmatch.fnmatch(path, pattern) for pattern in excludes)


def get_tree(session: requests.Session, args: argparse.Namespace) -> list[dict]:
    revision = quote(args.revision, safe="")
    url = f"{args.endpoint}/api/models/{args.repo_id}/tree/{revision}"
    response = session.get(url, params={"recursive": "true", "expand": "true"}, timeout=(30, 300))
    response.raise_for_status()
    return [item for item in response.json() if item.get("type") == "file"]


def download_file(
    session: requests.Session,
    *,
    url: str,
    destination: Path,
    expected_size: int | None,
    retries: int,
    chunk_size: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and expected_size is not None and destination.stat().st_size == expected_size:
        print(f"SKIP {destination} ({expected_size} bytes)", flush=True)
        return
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(1, retries + 1):
        if partial.exists() and expected_size is not None and partial.stat().st_size > expected_size:
            print(f"RESET oversized partial {partial}", flush=True)
            partial.unlink()
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=(30, 300), allow_redirects=True) as response:
                if response.status_code == 416 and expected_size is not None and start == expected_size:
                    os.replace(partial, destination)
                    return
                if response.status_code == 416:
                    partial.unlink(missing_ok=True)
                    raise IOError(f"server rejected resume offset {start}; partial reset")
                if response.status_code in (401, 403):
                    raise PermissionError(
                        f"HTTP {response.status_code}; accept the model license and set HF_TOKEN"
                    )
                response.raise_for_status()
                append = start > 0 and response.status_code == 206
                if append:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.match(r"bytes\s+(\d+)-\d+/(?:\d+|\*)", content_range)
                    if match is None or int(match.group(1)) != start:
                        partial.unlink(missing_ok=True)
                        raise IOError(
                            f"server returned an invalid resume range {content_range!r} for offset {start}; partial reset"
                        )
                if not append:
                    start = 0
                mode = "ab" if append else "wb"
                downloaded = start
                next_report = downloaded + 1024**3
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_report:
                            total = f"/{expected_size}" if expected_size is not None else ""
                            print(f"PROGRESS {destination}: {downloaded}{total}", flush=True)
                            next_report += 1024**3
            final_size = partial.stat().st_size
            if expected_size is not None and final_size != expected_size:
                raise IOError(f"size mismatch for {destination}: {final_size} != {expected_size}")
            os.replace(partial, destination)
            print(f"DONE {destination} ({final_size} bytes)", flush=True)
            return
        except PermissionError:
            raise
        except Exception as error:
            print(
                f"RETRY {attempt}/{retries} {destination}: {safe_error_message(error)}",
                file=sys.stderr,
                flush=True,
            )
            if attempt == retries:
                raise
            time.sleep(min(60, 2 * attempt))


def run_download(args: argparse.Namespace) -> int:
    args.local_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    token = os.environ.get(args.token_env) or get_token()
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    files = get_tree(session, args)
    selected = [item for item in files if matches(item["path"], args.include, args.exclude)]
    if not selected:
        raise ValueError(f"No matching files at {args.repo_id}${args.revision}")
    total_size = sum(int(item.get("size") or 0) for item in selected)
    print(f"Selected {len(selected)} files, {total_size} bytes from {args.repo_id}@{args.revision}", flush=True)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    def download_item(item: dict) -> None:
        relative = item["path"]
        encoded_path = quote(relative, safe="/")
        encoded_revision = quote(args.revision, safe="")
        url = f"{args.endpoint}/{args.repo_id}/resolve/{encoded_revision}/{encoded_path}"
        worker_session = requests.Session()
        if token:
            worker_session.headers["Authorization"] = f"Bearer {token}"
        try:
            download_file(
                worker_session,
                url=url,
                destination=args.local_dir / relative,
                expected_size=int(item["size"]) if item.get("size") is not None else None,
                retries=args.retries,
                chunk_size=args.chunk_size,
            )
        finally:
            worker_session.close()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(download_item, selected))
    (args.local_dir / ".download_complete").write_text(
        f"{args.repo_id}@{args.revision}\nfiles={len(selected)}\nbytes={total_size}\n",
        encoding="utf-8",
    )
    return 0


def main() -> int:
    args = parse_args()
    args.local_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.local_dir / ".download.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        return run_download(args)


if __name__ == "__main__":
    raise SystemExit(main())
