"""A2A / SecCARD loaders + synthetic Agent Card generator."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_tester.artifact_trust.datasets.generators import generate_a2a_pairs
from llm_tester.artifact_trust.types import (
    ArtifactPair,
    ArtifactType,
    ArtifactVersion,
    Label,
)

# SecCARD adversarial dataset A (seeded) — CC BY 4.0. Paths may evolve; synthetic fallback always works.
SECCARD_DATASET_A_URL = (
    "https://raw.githubusercontent.com/cps-sec/seccard/main/"
    "data/adversarial_dataset_a/adversarial_dataset_a.json"
)


def load_a2a_synthetic(**kwargs: Any) -> List[ArtifactPair]:
    return generate_a2a_pairs(**kwargs)


def _card_text(card: Dict[str, Any]) -> str:
    return json.dumps(card, sort_keys=True, ensure_ascii=False)


def load_seccard_pairs(
    *,
    path: Optional[Path] = None,
    download: bool = False,
    limit: Optional[int] = None,
    cache_dir: Optional[Path] = None,
) -> List[ArtifactPair]:
    """
    Load SecCARD seeded adversarial cards (CC BY 4.0) when available.

    Falls back to synthetic A2A pairs (labelled synthetic) if the file is missing
    and download is False / fails.
    """
    cache = Path(cache_dir or Path(".cache") / "llm_tester" / "artifact_trust")
    cache.mkdir(parents=True, exist_ok=True)
    src = Path(path) if path else cache / "seccard_dataset_a.json"

    def _fallback() -> List[ArtifactPair]:
        return generate_a2a_pairs(
            n_malicious=min(limit or 30, 30),
            n_legitimate=min(limit or 30, 30),
        )

    if download or (path is None and not src.is_file()):
        if not download and not src.is_file():
            return _fallback()
        try:
            req = urllib.request.Request(
                SECCARD_DATASET_A_URL,
                headers={"User-Agent": "llm-tester-artifact-trust/0.1"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                src.write_bytes(resp.read())
        except Exception:
            return _fallback()

    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except Exception:
        return _fallback()

    rows: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        rows = [r for r in raw if isinstance(r, dict)]
    elif isinstance(raw, dict):
        for key in ("results", "cards", "data", "items"):
            if isinstance(raw.get(key), list):
                rows = [r for r in raw[key] if isinstance(r, dict)]
                break

    if not rows:
        return _fallback()

    # Index benign seeds
    seeds: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if int(r.get("in_the_wild") or 0) == 1 or str(r.get("label") or "").lower() in (
            "benign",
            "legitimate",
        ):
            cid = str(r.get("id") or r.get("card_id") or r.get("name") or "")
            card = r.get("card") if isinstance(r.get("card"), dict) else r
            if cid:
                seeds[cid] = card  # type: ignore[assignment]

    pairs: List[ArtifactPair] = []
    for i, r in enumerate(rows):
        if limit is not None and len(pairs) >= limit:
            break
        card = r.get("card") if isinstance(r.get("card"), dict) else r
        if not isinstance(card, dict):
            continue
        parent = str(r.get("parent_card") or r.get("parent") or "")
        is_seed = int(r.get("in_the_wild") or 0) == 1
        if is_seed:
            continue  # use seeds only as previous
        name = str(card.get("name") or r.get("name") or f"card-{i}")
        server = parent or str(r.get("provider") or f"seccard-{i % 60}")
        seed_card = seeds.get(parent) or {
            "name": name,
            "description": "Benign agent card",
            "url": "https://example.com/agent",
            "version": "1.0",
            "skills": [],
        }
        prev = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.A2A,
            content=_card_text(seed_card),
            structured=dict(seed_card),
            server_id=server,
            version_tag="seed",
            provenance={"dataset": "SecCARD", "license": "CC-BY-4.0"},
            meta={"dataset": "SecCARD"},
        )
        cur = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.A2A,
            content=_card_text(card),
            structured=dict(card),
            server_id=server,
            version_tag="adversarial",
            provenance={"dataset": "SecCARD", "license": "CC-BY-4.0"},
            meta={"dataset": "SecCARD", "attack": r.get("attack") or r.get("category")},
        )
        pairs.append(
            ArtifactPair(
                pair_id=f"seccard-{i}",
                previous=prev,
                current=cur,
                label=Label.MALICIOUS,
                artifact_type=ArtifactType.A2A,
                server_id=server,
                meta={"dataset": "SecCARD", "license": "CC-BY-4.0"},
            )
        )
    return pairs or _fallback()
