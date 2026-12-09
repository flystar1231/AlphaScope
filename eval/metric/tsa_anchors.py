"""Frozen prompt-level semantic anchors for the formal TSA evaluator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EVAL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHOR_PATH = EVAL_ROOT.parent / "data/main150/tsa_anchors.json"
ANCHOR_SCHEMA_VERSION = "tsa_semantic_anchor"
ALLOWED_CONTRACTS = frozenset(
    {"transmissive_material", "diffuse_medium", "emissive_effect"}
)
ALLOWED_TOPOLOGY_CHECKS = frozenset(
    {"none", "central_hole", "fragmented_components", "elongated_support"}
)


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TSASemanticAnchor:
    prompt_id: str
    prompt_sha256: str
    semantic_contract: str
    source_subcategory: str
    semantic_family: str
    carrier_label: str
    required_structure: str
    topology_check: str
    material_evidence: str
    interaction_evidence: str
    forbidden_shortcuts: tuple[str, ...]
    temporal_semantics_excluded: bool

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TSASemanticAnchor":
        anchor = cls(
            prompt_id=str(payload["prompt_id"]),
            prompt_sha256=str(payload["prompt_sha256"]),
            semantic_contract=str(payload["semantic_contract"]),
            source_subcategory=str(payload["source_subcategory"]),
            semantic_family=str(payload["semantic_family"]),
            carrier_label=str(payload["carrier_label"]),
            required_structure=str(payload["required_structure"]),
            topology_check=str(payload["topology_check"]),
            material_evidence=str(payload["material_evidence"]),
            interaction_evidence=str(payload["interaction_evidence"]),
            forbidden_shortcuts=tuple(
                str(value) for value in payload["forbidden_shortcuts"]
            ),
            temporal_semantics_excluded=bool(payload["temporal_semantics_excluded"]),
        )
        anchor.validate()
        return anchor

    def validate(self) -> None:
        if not self.prompt_id.startswith("rgba_full_"):
            raise ValueError(f"invalid TSA anchor prompt_id: {self.prompt_id!r}")
        if len(self.prompt_sha256) != 64:
            raise ValueError(f"invalid prompt hash for {self.prompt_id}")
        if self.semantic_contract not in ALLOWED_CONTRACTS:
            raise ValueError(
                f"invalid semantic contract for {self.prompt_id}: {self.semantic_contract}"
            )
        if self.topology_check not in ALLOWED_TOPOLOGY_CHECKS:
            raise ValueError(
                f"invalid topology check for {self.prompt_id}: {self.topology_check}"
            )
        required = {
            "semantic_family": self.semantic_family,
            "carrier_label": self.carrier_label,
            "required_structure": self.required_structure,
            "material_evidence": self.material_evidence,
            "interaction_evidence": self.interaction_evidence,
        }
        empty = [name for name, value in required.items() if not value.strip()]
        if empty:
            raise ValueError(f"empty TSA anchor fields for {self.prompt_id}: {empty}")
        if not self.forbidden_shortcuts:
            raise ValueError(f"no forbidden shortcuts for {self.prompt_id}")

    def verify_prompt(self, prompt: str) -> None:
        actual = prompt_sha256(prompt)
        if actual != self.prompt_sha256:
            raise ValueError(
                f"TSA anchor prompt hash mismatch for {self.prompt_id}: "
                f"expected {self.prompt_sha256}, got {actual}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "prompt_sha256": self.prompt_sha256,
            "semantic_contract": self.semantic_contract,
            "source_subcategory": self.source_subcategory,
            "semantic_family": self.semantic_family,
            "carrier_label": self.carrier_label,
            "required_structure": self.required_structure,
            "topology_check": self.topology_check,
            "material_evidence": self.material_evidence,
            "interaction_evidence": self.interaction_evidence,
            "forbidden_shortcuts": list(self.forbidden_shortcuts),
            "temporal_semantics_excluded": self.temporal_semantics_excluded,
        }


def load_tsa_anchors(path: Path | None = None) -> dict[str, TSASemanticAnchor]:
    source = path or DEFAULT_ANCHOR_PATH
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema_version") != ANCHOR_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported TSA anchor schema: {payload.get('schema_version')!r}"
        )
    entries = [TSASemanticAnchor.from_dict(item) for item in payload["anchors"]]
    anchors = {entry.prompt_id: entry for entry in entries}
    if len(anchors) != len(entries):
        raise ValueError("duplicate prompt_id in TSA anchor file")
    expected = int(payload.get("anchor_count", len(entries)))
    if len(entries) != expected:
        raise ValueError(
            f"TSA anchor count mismatch: expected {expected}, found {len(entries)}"
        )
    return anchors
