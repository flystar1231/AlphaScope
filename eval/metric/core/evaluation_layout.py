"""Output directories for evaluator runs and comparisons."""

from __future__ import annotations

import re
from pathlib import Path

from metric import EVALUATOR_VERSION, METRIC_SPEC_VERSION


def _version_slug(version: str) -> str:
    value = re.sub(r"[^0-9A-Za-z]+", "_", str(version).strip()).strip("_")
    if not value:
        raise ValueError("version must contain at least one letter or digit")
    return value


def metric_spec_dirname(metric_spec_version: str) -> str:
    return f"metric_spec_{_version_slug(metric_spec_version)}"


def evaluator_dirname(evaluator_version: str) -> str:
    return f"evaluator_{_version_slug(evaluator_version)}"


def version_root(base: Path, metric_spec_version: str, evaluator_version: str) -> Path:
    """Return the directory shared by runs and audits for one exact version pair."""

    if (metric_spec_version, evaluator_version) == (METRIC_SPEC_VERSION, EVALUATOR_VERSION):
        return base
    return (
        base
        / metric_spec_dirname(metric_spec_version)
        / evaluator_dirname(evaluator_version)
    )


def runs_root(base: Path, metric_spec_version: str, evaluator_version: str) -> Path:
    return version_root(base, metric_spec_version, evaluator_version) / "runs"


def audits_root(base: Path, metric_spec_version: str, evaluator_version: str) -> Path:
    return version_root(base, metric_spec_version, evaluator_version) / "audits"


def comparisons_root(
    base: Path, metric_spec_version: str, evaluator_version: str
) -> Path:
    return version_root(base, metric_spec_version, evaluator_version) / "comparisons"


def evaluation_dir(
    base: Path,
    metric_spec_version: str,
    evaluator_version: str,
    eval_name: str,
) -> Path:
    name = Path(eval_name)
    if name.name != eval_name or eval_name in {"", ".", ".."}:
        raise ValueError("--eval-name must be one folder name, not a path")
    return runs_root(base, metric_spec_version, evaluator_version) / eval_name
