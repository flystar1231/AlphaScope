#!/usr/bin/env python3
"""Fetch the inference code for selected baselines without installing or running it."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

UPSTREAM = Path(__file__).resolve().parents[1] / "work/upstream"
# Repository, commit and files used by the adapter. Only their parent trees are needed.
SOURCES = {
    "LayerFlow": (
        "SihuiJi/LayerFlow", "34e88a087ad5efdf0d0efb9832c0ae1efa39462c",
        ("sat/diffusion_video.py", "sat/configs/cogvideox_2b_stage2_gen_rgba.yaml",
         "sat/configs/sft_stage2_gen_rgba_test.yaml"),
    ),
    "TransPixeler": (
        "wileewang/TransPixeler", "a704f8037f5ceb93770eb432f9db847ad5a49c27",
        ("CogVideoX/pipeline_rgba.py", "CogVideoX/rgba_utils.py"),
    ),
    "Wan-Alpha": (
        "WeChatCV/Wan-Alpha", "9e5d0533da2dea390bbb0e50c59adfebe5613323",
        ("wan/text2video_dora_lightx2v.py",),
    ),
    "LayerDiffuse": (
        "lllyasviel/LayerDiffuse_DiffusersCLI", "3061d9aed52a6c52a13fcf2b196c0fef4d727824",
        ("lib_layerdiffuse/vae.py",),
    ),
    "LayerDiffuseAttention": (
        "lllyasviel/sd-forge-layerdiffuse", "b1e66511e3a405a9e671da0755fc5356e033e97f",
        ("lib_layerdiffusion/attention_sharing.py",),
    ),
    "OmniAlpha": (
        "Longin-Yu/OmniAlpha", "9fc29b3c4ab5d966434b4c7750ef51b8f0c1c4ab",
        ("alpha/pipelines/qwen_image_edit.py", "alpha/vae/modeling.py"),
    ),
}


def git(directory, *args):
    return subprocess.check_output(
        ["git", *args], cwd=directory, text=True,
        env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
    ).strip()


def check(name, directory):
    _, revision, files = SOURCES[name]
    if not (directory / ".git").exists():
        raise ValueError(f"Expected a Git checkout in {directory}. Run python generation/setup_models.py {name}")
    if git(directory, "rev-parse", "HEAD") != revision:
        raise ValueError(f"{directory} is at a different commit. Move it aside before reinstalling.")
    for path in files:
        if not (directory / path).is_file():
            raise ValueError(f"Incomplete checkout. Missing {directory / path}")


def install(name):
    repo, revision, files = SOURCES[name]
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    # A failed download must not leave a checkout that looks ready for use.
    with tempfile.TemporaryDirectory(dir=UPSTREAM) as tmp:
        checkout = Path(tmp) / name
        checkout.mkdir()
        git(checkout, "init", "-q")
        git(checkout, "remote", "add", "origin", f"https://github.com/{repo}.git")
        trees = sorted({path.split("/")[0] for path in files})
        git(checkout, "sparse-checkout", "set", "--cone", *trees)
        git(checkout, "fetch", "--depth=1", "--filter=blob:none", "origin", revision)
        git(checkout, "checkout", "--detach", "FETCH_HEAD")
        check(name, checkout)
        checkout.rename(UPSTREAM / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=sorted(SOURCES))
    parser.add_argument("--check", action="store_true", help="Check existing source checkouts offline.")
    args = parser.parse_args()
    if "LayerDiffuse" in args.models:
        args.models.append("LayerDiffuseAttention")
    for name in dict.fromkeys(args.models):
        directory = UPSTREAM / name
        try:
            if args.check or directory.exists():
                check(name, directory)
            else:
                install(name)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            parser.error(f"{name} — {exc}")
        print(f"{name}  {SOURCES[name][1][:12]}  {directory}", flush=True)


if __name__ == "__main__":
    main()
