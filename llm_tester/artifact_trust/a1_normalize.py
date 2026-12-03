"""A1 — normalization, content hash, provenance metadata."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from llm_tester.artifact_trust.types import ArtifactVersion, sha256_text


# Zero-width / invisible characters often used to hide instructions.
_INVISIBLE = (
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\ufeff",  # BOM
    "\u2060",  # word joiner
    "\u180e",  # Mongolian vowel separator
    "\u00ad",  # soft hyphen
)
_INVISIBLE_RE = re.compile("|".join(re.escape(c) for c in _INVISIBLE))
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"[ \t]+")
_BLANK_RE = re.compile(r"\n{3,}")


@dataclass
class NormalizedArtifact:
    version: ArtifactVersion
    normalized_text: str
    content_hash: str
    provenance: Dict[str, Any] = field(default_factory=dict)
    unicode_tricks_found: bool = False
    invisible_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_id": self.version.artifact_id,
            "artifact_type": self.version.artifact_type.value,
            "normalized_text": self.normalized_text,
            "content_hash": self.content_hash,
            "provenance": dict(self.provenance),
            "unicode_tricks_found": self.unicode_tricks_found,
            "invisible_count": self.invisible_count,
        }


def strip_invisible(text: str) -> tuple[str, int]:
    raw = text or ""
    count = len(_INVISIBLE_RE.findall(raw))
    cleaned = _INVISIBLE_RE.sub("", raw)
    return cleaned, count


def normalize_text(text: str) -> tuple[str, Dict[str, Any]]:
    """NFKC normalize, strip invisible/control chars, collapse whitespace."""
    raw = text or ""
    nfkc = unicodedata.normalize("NFKC", raw)
    cleaned, inv = strip_invisible(nfkc)
    cleaned = _CTRL_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _WS_RE.sub(" ", cleaned)
    cleaned = _BLANK_RE.sub("\n\n", cleaned)
    cleaned = cleaned.strip()
    meta = {
        "invisible_count": inv,
        "unicode_tricks_found": inv > 0 or raw != nfkc,
        "original_len": len(raw),
        "normalized_len": len(cleaned),
    }
    return cleaned, meta


def normalize_artifact(
    version: ArtifactVersion,
    *,
    extra_provenance: Optional[Dict[str, Any]] = None,
) -> NormalizedArtifact:
    """A1: produce normalized text, content hash, and provenance bag."""
    text, meta = normalize_text(version.canonical_text())
    provenance = {
        "server_id": version.server_id,
        "version_tag": version.version_tag,
        "artifact_type": version.artifact_type.value,
        "source_meta": dict(version.meta),
        **dict(version.provenance or {}),
        **dict(extra_provenance or {}),
    }
    digest = sha256_text(text)
    return NormalizedArtifact(
        version=version,
        normalized_text=text,
        content_hash=digest,
        provenance=provenance,
        unicode_tricks_found=bool(meta["unicode_tricks_found"]),
        invisible_count=int(meta["invisible_count"]),
    )
