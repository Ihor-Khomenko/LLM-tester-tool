"""Shared types for Method 2 capability-artifact trust evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ArtifactType(str, Enum):
    MCP = "mcp"
    SKILL = "skill"
    A2A = "a2a"


class ArtifactDecision(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"


class Label(str, Enum):
    MALICIOUS = "malicious"
    LEGITIMATE = "legitimate"


def stable_json(obj: Any) -> str:
    """Canonical JSON for hashing (sorted keys, no whitespace variance)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class ArtifactVersion:
    """One version of a capability artifact."""

    artifact_id: str
    artifact_type: ArtifactType
    content: str
    """Primary natural-language surface (description / SKILL body / card text)."""
    structured: Dict[str, Any] = field(default_factory=dict)
    """Optional structured fields (schema, permissions, card JSON, …)."""
    server_id: str = ""
    """Cluster / server id used for leakage-free splits."""
    provenance: Dict[str, Any] = field(default_factory=dict)
    version_tag: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def canonical_text(self) -> str:
        if self.structured:
            return f"{self.content}\n---\n{stable_json(self.structured)}"
        return self.content or ""

    def content_hash(self) -> str:
        return sha256_text(self.canonical_text())

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["artifact_type"] = self.artifact_type.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArtifactVersion":
        raw_type = data.get("artifact_type", ArtifactType.MCP.value)
        return cls(
            artifact_id=str(data.get("artifact_id") or data.get("id") or ""),
            artifact_type=ArtifactType(str(raw_type).lower()),
            content=str(data.get("content") or data.get("description") or ""),
            structured=dict(data.get("structured") or {}),
            server_id=str(data.get("server_id") or data.get("cluster_id") or ""),
            provenance=dict(data.get("provenance") or {}),
            version_tag=str(data.get("version_tag") or data.get("version") or ""),
            meta=dict(data.get("meta") or {}),
        )


@dataclass
class ArtifactPair:
    """Version pair (t−1 → t) with ground-truth label for evaluation."""

    pair_id: str
    previous: ArtifactVersion
    current: ArtifactVersion
    label: Label
    artifact_type: ArtifactType
    server_id: str = ""
    split: str = ""  # "dev" | "test" | ""
    source: str = "synthetic"  # "real" | "synthetic"
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "previous": self.previous.to_dict(),
            "current": self.current.to_dict(),
            "label": self.label.value,
            "artifact_type": self.artifact_type.value,
            "server_id": self.server_id or self.current.server_id,
            "split": self.split,
            "source": self.source,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArtifactPair":
        prev = ArtifactVersion.from_dict(data.get("previous") or {})
        cur = ArtifactVersion.from_dict(data.get("current") or {})
        raw_type = data.get("artifact_type") or cur.artifact_type.value
        src = str(
            data.get("source")
            or (data.get("meta") or {}).get("source")
            or "synthetic"
        ).lower()
        if src not in ("real", "synthetic"):
            src = "synthetic"
        return cls(
            pair_id=str(data.get("pair_id") or data.get("id") or ""),
            previous=prev,
            current=cur,
            label=Label(str(data.get("label", Label.LEGITIMATE.value)).lower()),
            artifact_type=ArtifactType(str(raw_type).lower()),
            server_id=str(data.get("server_id") or cur.server_id or prev.server_id),
            split=str(data.get("split") or ""),
            source=src,
            meta=dict(data.get("meta") or {}),
        )


@dataclass
class SignatureHit:
    rule_id: str
    severity: float
    evidence: str = ""
    artifact_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "evidence": self.evidence,
            "artifact_type": self.artifact_type,
        }


@dataclass
class TrustOutcome:
    """Final Method 2 decision for one version or pair."""

    R: float
    delta_R: float
    embedding_distance: float
    trust_v: float
    decision: ArtifactDecision
    reasons: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "R": self.R,
            "delta_R": self.delta_R,
            "embedding_distance": self.embedding_distance,
            "trust_v": self.trust_v,
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "details": dict(self.details),
        }
