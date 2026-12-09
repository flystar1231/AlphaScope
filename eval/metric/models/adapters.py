"""Model adapters used by metric implementations.

The adapters are intentionally thin wrappers around external libraries. They
own local weight lookup and failure messages, while metric modules own scoring
logic.
"""

from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from metric.core.types import EvalConfig
from metric.models import available_models, get_model_dir


def _require_available(key: str) -> Path:
    available = available_models()
    if not available.get(key, False):
        raise RuntimeError(
            f"Metric model '{key}' is missing or incomplete. Run metric/models/download_models.py."
        )
    return get_model_dir(key)


def _resolve_vlm_model_dir(config: EvalConfig) -> Path:
    """Resolve an explicit experimental VLM path before the model registry."""
    configured_path = str(config.vlm.get("model_path", "")).strip()
    if not configured_path:
        return _require_available(str(config.vlm["model_key"]))
    model_dir = Path(configured_path).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Configured VLM model path is not a directory: {model_dir}"
        )
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Configured VLM model path has no config.json: {model_dir}"
        )
    return model_dir


def _to_pil(frame_rgb):
    import numpy as np
    from PIL import Image

    array = (np.clip(frame_rgb, 0.0, 1.0) * 255.0 + 0.5).astype("uint8")
    return Image.fromarray(array, mode="RGB")


class QwenVLMJudge:
    """Local Qwen2.5-VL/Qwen3-VL judge used by VLM-backed metrics."""

    def __init__(self, config: EvalConfig):
        self.config = config
        self.device = config.device
        self._model = None
        self._processor = None
        self._model_type = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor

        model_dir = _resolve_vlm_model_dir(self.config)
        model_config = json.loads(
            (model_dir / "config.json").read_text(encoding="utf-8")
        )
        self._model_type = str(model_config.get("model_type", "")).strip()
        if self._model_type != "qwen3_vl":
            raise RuntimeError(
                f"Unsupported Qwen VLM model_type '{self._model_type}' in {model_dir}"
            )
        try:
            from transformers import Qwen3VLForConditionalGeneration as model_class
        except ImportError as exc:
            raise RuntimeError(
                "transformers with Qwen3-VL support is required for this VLM config."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(
            model_dir, local_files_only=True
        )
        dtype_name = str(self.config.vlm.get("dtype", "auto")).strip().lower()
        if not self.device.startswith("cuda"):
            dtype = torch.float32
        elif dtype_name in {"bfloat16", "bf16"}:
            dtype = torch.bfloat16
        elif dtype_name in {"float16", "fp16"}:
            dtype = torch.float16
        else:
            dtype = "auto"
        self._model = model_class.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=dtype,
            device_map="auto" if self.device.startswith("cuda") else None,
        )
        if not self.device.startswith("cuda"):
            self._model.to(self.device)
        self._model.eval()

    def _prepare_multimodal_inputs(
        self,
        frames_rgb,
        judge_prompt: str,
        temporal_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the exact Qwen chat inputs used for generation or probing."""
        self._load()
        images = [_to_pil(frame) for frame in frames_rgb]
        input_mode = str(self.config.vlm.get("input_mode", "images")).strip().lower()
        use_native_video = bool(
            self._model_type == "qwen3_vl"
            and temporal_metadata is not None
            and (input_mode == "video")
        )
        use_timestamped_images = bool(
            self._model_type == "qwen3_vl"
            and temporal_metadata is not None
            and (input_mode == "timestamped_images")
        )
        if use_native_video:
            content = [{"type": "video"}]
        elif use_timestamped_images:
            fps = float(temporal_metadata.get("fps") or 0.0)
            total_num_frames = int(temporal_metadata["total_num_frames"])
            content = [
                {
                    "type": "text",
                    "text": "The following images are sampled frames from one video in chronological order. Use their frame numbers and timestamps to judge motion and temporal coherence.\n",
                }
            ]
            for ordinal, (image, frame_index) in enumerate(
                zip(images, temporal_metadata["frames_indices"], strict=True), start=1
            ):
                timestamp = float(frame_index) / fps if fps > 0.0 else None
                time_label = f", t={timestamp:.3f}s" if timestamp is not None else ""
                content.append(
                    {
                        "type": "text",
                        "text": f"\nSample {ordinal}/{len(images)}: source frame {frame_index}/{total_num_frames - 1}{time_label}\n",
                    }
                )
                content.append({"type": "image", "image": image})
        else:
            content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": judge_prompt})
        messages = [{"role": "user", "content": content}]
        if use_native_video:
            from transformers.video_utils import VideoMetadata

            height, width = frames_rgb.shape[1:3]
            metadata = VideoMetadata(
                total_num_frames=int(temporal_metadata["total_num_frames"]),
                fps=temporal_metadata.get("fps"),
                width=int(width),
                height=int(height),
                frames_indices=[
                    int(index) for index in temporal_metadata["frames_indices"]
                ],
            )
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text],
                videos=[images],
                video_metadata=[metadata],
                do_sample_frames=False,
                return_tensors="pt",
            )
        elif self._model_type == "qwen3_vl":
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        else:
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(text=[text], images=images, return_tensors="pt")
        return {
            key: value.to(self._model.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    def _generate_json(
        self,
        frames_rgb,
        judge_prompt: str,
        temporal_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import torch

        inputs = self._prepare_multimodal_inputs(
            frames_rgb, judge_prompt, temporal_metadata
        )
        generation_kwargs = {"max_new_tokens": int(self.config.vlm["max_new_tokens"])}
        if "do_sample" in self.config.vlm:
            generation_kwargs["do_sample"] = bool(self.config.vlm["do_sample"])
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **generation_kwargs)
        prompt_len = inputs["input_ids"].shape[-1]
        generated = output_ids[:, prompt_len:]
        decoded = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
        return _parse_json_object(decoded)

    def score(
        self,
        frames_rgb,
        judge_prompt: str,
        temporal_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._generate_json(
            frames_rgb, judge_prompt, temporal_metadata=temporal_metadata
        )


def _parse_json_object(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search("\\{.*\\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


class VBenchAdapter:
    """Strict VBench wrapper for RGB video quality metrics."""

    def __init__(self, config: EvalConfig):
        self.config = config
        self._runner = None
        self._output_path: Path | None = None

    def _dimension(self, metric_name: str) -> str:
        mapping = {
            "Aesthetic Quality": "aesthetic_quality",
            "Motion Smoothness": "motion_smoothness",
            "Temporal Flickering": "temporal_flickering",
        }
        return mapping[metric_name]

    def _link_file(self, source: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            return
        target.symlink_to(source)

    def _prepare_cache(self, output_path: Path, dimension: str) -> Path:
        cache_dir = output_path / "model_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if dimension == "aesthetic_quality":
            model_dir = _require_available(
                str(self.config.models["vbench_aesthetic_key"])
            )
            self._link_file(
                model_dir / "ViT-L-14.pt", cache_dir / "clip_model" / "ViT-L-14.pt"
            )
            self._link_file(
                model_dir / "sa_0_4_vit_l_14_linear.pth",
                cache_dir
                / "aesthetic_model"
                / "emb_reader"
                / "sa_0_4_vit_l_14_linear.pth",
            )
        elif dimension == "motion_smoothness":
            model_dir = _require_available(str(self.config.models["vbench_motion_key"]))
            self._link_file(
                model_dir / "AMT-S.yaml", cache_dir / "amt_model" / "AMT-S.yaml"
            )
            self._link_file(
                model_dir / "amt-s.pth", cache_dir / "amt_model" / "amt-s.pth"
            )
        return cache_dir

    def _configure_cache(self, cache_dir: Path) -> None:
        os.environ["VBENCH_CACHE_DIR"] = str(cache_dir)
        try:
            import vbench.utils as vbench_utils
        except ImportError:
            return
        vbench_utils.CACHE_DIR = str(cache_dir)

    def _ensure_pkg_resources_compat(self) -> None:
        import importlib.machinery
        import importlib.util
        import sys
        import types

        if "pkg_resources" in sys.modules:
            pkg_resources = sys.modules["pkg_resources"]
            if getattr(pkg_resources, "__spec__", None) is None:
                pkg_resources.__spec__ = importlib.machinery.ModuleSpec(
                    "pkg_resources", loader=None
                )
            return
        if importlib.util.find_spec("pkg_resources") is not None:
            return
        import packaging
        import packaging.version

        pkg_resources = types.ModuleType("pkg_resources")
        pkg_resources.packaging = packaging
        pkg_resources.__spec__ = importlib.machinery.ModuleSpec(
            "pkg_resources", loader=None
        )
        sys.modules["pkg_resources"] = pkg_resources

    def _get_runner(self, output_path: Path):
        if self._runner is not None and self._output_path == output_path:
            return self._runner
        try:
            import vbench
            from vbench import VBench
        except ImportError as exc:
            raise RuntimeError(
                "The VBench Python package is required for Aesthetic Quality Motion Smoothness, and Temporal Flickering. Install VBench in the evaluation environment."
            ) from exc
        full_info_path = (
            Path(vbench.__file__).resolve().parent / "VBench_full_info.json"
        )
        if not full_info_path.exists():
            raise FileNotFoundError(f"Missing VBench_full_info.json: {full_info_path}")
        output_path.mkdir(parents=True, exist_ok=True)
        self._runner = VBench(self.config.device, str(full_info_path), str(output_path))
        self._output_path = output_path
        return self._runner

    def score(
        self, metric_name: str, video_path: Path, output_path: Path | None = None
    ) -> float:
        if not video_path.exists():
            raise FileNotFoundError(video_path)
        dimension = self._dimension(metric_name)
        target_output = output_path or Path("evaluations") / "_vbench_cache"
        cache_dir = self._prepare_cache(target_output, dimension)
        self._configure_cache(cache_dir)
        if dimension == "aesthetic_quality":
            self._ensure_pkg_resources_compat()
        runner = self._get_runner(target_output)
        name = f"{video_path.stem}_{dimension}"
        result = runner.evaluate(
            videos_path=str(video_path),
            name=name,
            dimension_list=[dimension],
            local=True,
            mode="custom_input",
        )
        if result is None:
            result_file = target_output / f"{name}_eval_results.json"
            if not result_file.exists():
                raise RuntimeError(
                    f"VBench did not return a result or write {result_file}"
                )
            result = json.loads(result_file.read_text(encoding="utf-8"))
        return _extract_score(result, dimension)


def _extract_score(result: Any, metric_name: str) -> float:
    if isinstance(result, (int, float)):
        return float(result)
    if isinstance(result, (list, tuple)):
        for item in result:
            try:
                return _extract_score(item, metric_name)
            except RuntimeError:
                continue
    if isinstance(result, dict):
        for key in [
            metric_name,
            metric_name.lower().replace(" ", "_"),
            "score",
            "avg_score",
            "video_results",
        ]:
            if key in result:
                try:
                    return _extract_score(result[key], metric_name)
                except RuntimeError:
                    continue
        for value in result.values():
            try:
                return _extract_score(value, metric_name)
            except RuntimeError:
                continue
    raise RuntimeError(
        f"Could not extract VBench score for {metric_name} from {result!r}"
    )


@dataclass
class ModelContext:
    config: EvalConfig
    vlm: QwenVLMJudge | None = None
    vbench: VBenchAdapter | None = None
    runtime_cache: dict[str, Any] = field(default_factory=dict)

    def get_vlm(self) -> QwenVLMJudge:
        if self.vlm is None:
            self.vlm = QwenVLMJudge(self.config)
        return self.vlm

    def get_vbench(self) -> VBenchAdapter:
        if self.vbench is None:
            self.vbench = VBenchAdapter(self.config)
        return self.vbench
