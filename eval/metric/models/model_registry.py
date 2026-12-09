"""Local registry for AlphaScope metric model dependencies."""

from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

MODELS_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RemoteFile:
    """A downloadable file and its expected local location."""

    relative_path: Path
    url: str
    min_bytes: int = 1


@dataclass(frozen=True)
class ModelSpec:
    """A metric model dependency group."""

    key: str
    name: str
    local_dir: Path
    metrics: tuple[str, ...]
    files: tuple[RemoteFile, ...]
    size_note: str
    required_for_full_benchmark: bool = True
    notes: str = ""


def _hf(repo_id: str, filename: str) -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{endpoint}/{repo_id}/resolve/main/{filename}"


def _rel(local_dir: str, filename: str, url: str, min_bytes: int = 1) -> RemoteFile:
    return RemoteFile(Path(local_dir) / filename, url, min_bytes=min_bytes)


QWEN3_VL_8B_DIR = "qwen3_vl/Qwen3-VL-8B-Instruct"
VBENCH_AESTHETIC_DIR = "vbench/aesthetic_quality"
VBENCH_MOTION_DIR = "vbench/motion_smoothness"
MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3_vl_8b": ModelSpec(
        key="qwen3_vl_8b",
        name="Qwen3-VL-8B-Instruct",
        local_dir=Path(QWEN3_VL_8B_DIR),
        metrics=("TA", "Naturalness"),
        size_note="about 17 GB",
        notes="Default deterministic VLM scorer for text alignment and naturalness.",
        files=(
            _rel(
                QWEN3_VL_8B_DIR,
                "chat_template.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "chat_template.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "config.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "config.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "generation_config.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "generation_config.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "merges.txt",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "merges.txt"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "model-00001-of-00004.safetensors",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "model-00001-of-00004.safetensors"),
                min_bytes=1000000000,
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "model-00002-of-00004.safetensors",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "model-00002-of-00004.safetensors"),
                min_bytes=1000000000,
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "model-00003-of-00004.safetensors",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "model-00003-of-00004.safetensors"),
                min_bytes=1000000000,
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "model-00004-of-00004.safetensors",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "model-00004-of-00004.safetensors"),
                min_bytes=1000000000,
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "model.safetensors.index.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "model.safetensors.index.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "preprocessor_config.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "preprocessor_config.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "tokenizer.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "tokenizer.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "tokenizer_config.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "tokenizer_config.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "video_preprocessor_config.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "video_preprocessor_config.json"),
            ),
            _rel(
                QWEN3_VL_8B_DIR,
                "vocab.json",
                _hf("Qwen/Qwen3-VL-8B-Instruct", "vocab.json"),
            ),
        ),
    ),
    "vbench_aesthetic_quality": ModelSpec(
        key="vbench_aesthetic_quality",
        name="VBench Aesthetic Quality",
        local_dir=Path(VBENCH_AESTHETIC_DIR),
        metrics=("Aesthetic Quality",),
        size_note="about 900 MB, mostly CLIP ViT-L/14",
        notes="VBench uses OpenAI CLIP ViT-L/14 image features plus the LAION aesthetic linear head.",
        files=(
            _rel(
                VBENCH_AESTHETIC_DIR,
                "ViT-L-14.pt",
                "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
                min_bytes=500000000,
            ),
            _rel(
                VBENCH_AESTHETIC_DIR,
                "sa_0_4_vit_l_14_linear.pth",
                "https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_l_14_linear.pth",
            ),
        ),
    ),
    "vbench_motion_smoothness": ModelSpec(
        key="vbench_motion_smoothness",
        name="VBench Motion Smoothness",
        local_dir=Path(VBENCH_MOTION_DIR),
        metrics=("Motion Smoothness",),
        size_note="about 50 MB",
        notes="VBench AMT-S frame interpolation dependency.",
        files=(
            _rel(
                VBENCH_MOTION_DIR,
                "AMT-S.yaml",
                "https://raw.githubusercontent.com/Vchitect/VBench/master/pretrained/amt_model/AMT-S.yaml",
            ),
            _rel(
                VBENCH_MOTION_DIR,
                "amt-s.pth",
                "https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth",
                min_bytes=10000000,
            ),
        ),
    ),
}
DEFAULT_MODEL_KEYS = (
    "qwen3_vl_8b",
    "vbench_aesthetic_quality",
    "vbench_motion_smoothness",
)
GROUPS: dict[str, tuple[str, ...]] = {
    "all": DEFAULT_MODEL_KEYS,
    "default": DEFAULT_MODEL_KEYS,
    "vlm": ("qwen3_vl_8b",),
    "vbench": ("vbench_aesthetic_quality", "vbench_motion_smoothness"),
}


def get_model_dir(key: str, root: Path | None = None) -> Path:
    spec = MODEL_SPECS[key]
    return (root or MODELS_ROOT) / spec.local_dir


def expected_files(key: str, root: Path | None = None) -> list[Path]:
    base = root or MODELS_ROOT
    return [base / remote.relative_path for remote in MODEL_SPECS[key].files]


def file_integrity_issue(
    path: Path, min_bytes: int, validate_safetensors: bool = True
) -> str | None:
    """Return a human-readable file problem, or None when the file is usable."""
    if not path.exists():
        return f"missing {path}"
    actual_bytes = path.stat().st_size
    if actual_bytes < min_bytes:
        return f"too small {path} ({actual_bytes} bytes)"
    if validate_safetensors and path.suffix == ".safetensors":
        try:
            from safetensors import safe_open
        except ImportError:
            return None
        try:
            with safe_open(path, framework="pt", device="cpu") as handle:
                len(handle.keys())
        except Exception as exc:
            return f"invalid safetensors {path} ({type(exc).__name__}: {exc})"
    return None


def missing_files(key: str, root: Path | None = None) -> list[Path]:
    base = root or MODELS_ROOT
    missing: list[Path] = []
    for remote in MODEL_SPECS[key].files:
        path = base / remote.relative_path
        if file_integrity_issue(path, remote.min_bytes) is not None:
            missing.append(path)
    return missing


def available_models(root: Path | None = None) -> dict[str, bool]:
    return {key: not missing_files(key, root=root) for key in MODEL_SPECS}
