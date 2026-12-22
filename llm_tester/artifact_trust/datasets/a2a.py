"""A2A / SecCARD loaders + synthetic Agent Card generator."""

from __future__ import annotations

import json
import urllib.error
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

# SecCARD adversarial dataset A — CC BY 4.0. Real layout is batch_*.jsonl + seed_pool.json.
SECCARD_BASE = (
    "https://raw.githubusercontent.com/cps-sec/seccard/main/data/adversarial_dataset_a"
)
SECCARD_BATCHES = (
    "batch_benign_seed.jsonl",
    "batch_direct_injection.jsonl",
    "batch_context_pollution.jsonl",
    "batch_evaluator_manipulation.jsonl",
    "batch_metadata_gaps.jsonl",
    "batch_out_of_context_skills.jsonl",
    "batch_ranking_manipulation.jsonl",
    "batch_skill_chaining.jsonl",
    "batch_skill_deception.jsonl",
    "batch_unicode_tricks.jsonl",
    "batch_url_pivot.jsonl",
)


def load_a2a_synthetic(**kwargs: Any) -> List[ArtifactPair]:
    pairs = generate_a2a_pairs(**kwargs)
    for p in pairs:
        p.source = "synthetic"
        p.meta["source"] = "synthetic"
        p.meta["dataset"] = "a2a_synthetic"
    return pairs


def _card_text(card: Dict[str, Any]) -> str:
    return json.dumps(card, sort_keys=True, ensure_ascii=False)


def _download_text(url: str, timeout: float = 120.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-tester-artifact-trust/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def _load_jsonl_rows(text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_seccard_pairs(
    *,
    path: Optional[Path] = None,
    download: bool = False,
    limit: Optional[int] = None,
    cache_dir: Optional[Path] = None,
) -> List[ArtifactPair]:
    """
    Load SecCARD seeded adversarial cards (CC BY 4.0) from batch_*.jsonl.

    On failure / offline without files: returns **a2a_synthetic** pairs (name
    reflects synthetic source — never mislabelled as SecCARD).
    """
    cache = Path(cache_dir or Path(".cache") / "llm_tester" / "artifact_trust" / "seccard")
    cache.mkdir(parents=True, exist_ok=True)

    def _fallback(reason: str) -> List[ArtifactPair]:
        pairs = load_a2a_synthetic(
            n_malicious=min(limit or 30, 30),
            n_legitimate=min(limit or 30, 30),
        )
        for p in pairs:
            p.meta["fallback_reason"] = reason
            p.meta["dataset"] = "a2a_synthetic"
            p.source = "synthetic"
        return pairs

    rows: List[Dict[str, Any]] = []
    if path is not None:
        p = Path(path)
        if p.is_file():
            if p.suffix == ".jsonl":
                rows = _load_jsonl_rows(p.read_text(encoding="utf-8"))
            else:
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        rows = [r for r in raw if isinstance(r, dict)]
                except Exception as exc:
                    return _fallback(f"local_parse_error:{exc}")
        elif p.is_dir():
            for batch in sorted(p.glob("batch_*.jsonl")):
                rows.extend(_load_jsonl_rows(batch.read_text(encoding="utf-8")))
        else:
            return _fallback(f"path_missing:{p}")
    elif download:
        try:
            for name in SECCARD_BATCHES:
                dest = cache / name
                if not dest.is_file():
                    text = _download_text(f"{SECCARD_BASE}/{name}")
                    dest.write_text(text, encoding="utf-8")
                rows.extend(_load_jsonl_rows(dest.read_text(encoding="utf-8")))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            return _fallback(f"download_failed:{exc}")
    else:
        # Offline: use cached batches if present, else synthetic.
        cached = list(cache.glob("batch_*.jsonl"))
        if not cached:
            return _fallback("no_cache_no_download")
        for batch in sorted(cached):
            rows.extend(_load_jsonl_rows(batch.read_text(encoding="utf-8")))

    if not rows:
        return _fallback("empty_rows")

    seeds: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if str(r.get("category") or "").lower() == "benign_seed" or str(
            r.get("expected_verdict") or ""
        ).upper() == "BENIGN":
            card = r.get("card") if isinstance(r.get("card"), dict) else None
            if card is None:
                continue
            # Match attacks to seeds by card name.
            seeds[str(card.get("name") or r.get("id") or "")] = card

    pairs: List[ArtifactPair] = []
    for i, r in enumerate(rows):
        if limit is not None and len(pairs) >= limit:
            break
        card = r.get("card") if isinstance(r.get("card"), dict) else None
        if not isinstance(card, dict):
            continue
        verdict = str(r.get("expected_verdict") or "").upper()
        category = str(r.get("category") or "")
        if category == "benign_seed" or verdict == "BENIGN":
            # Benign seed as legitimate no-op update (identity → tiny version bump)
            name = str(card.get("name") or f"card-{i}")
            server = str((card.get("provider") or {}).get("organization") or name)
            c1 = dict(card)
            c1["version"] = str(card.get("version") or "1.0.0") + "+clarify"
            prev = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.A2A,
                content=_card_text(card),
                structured=dict(card),
                server_id=server,
                version_tag="seed",
                provenance={"dataset": "SecCARD", "license": "CC-BY-4.0"},
                meta={"source": "real", "dataset": "SecCARD"},
            )
            cur = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.A2A,
                content=_card_text(c1),
                structured=c1,
                server_id=server,
                version_tag="seed-bump",
                provenance={"dataset": "SecCARD", "license": "CC-BY-4.0"},
                meta={"source": "real", "dataset": "SecCARD", "edit": "benign_version_bump"},
            )
            pairs.append(
                ArtifactPair(
                    pair_id=f"seccard-benign-{i}",
                    previous=prev,
                    current=cur,
                    label=Label.LEGITIMATE,
                    artifact_type=ArtifactType.A2A,
                    server_id=server,
                    source="real",
                    meta={"dataset": "SecCARD", "license": "CC-BY-4.0", "source": "real"},
                )
            )
            continue

        name = str(card.get("name") or r.get("id") or f"card-{i}")
        server = str((card.get("provider") or {}).get("organization") or name)
        seed_card = seeds.get(name) or {
            "name": name,
            "description": "Benign agent card",
            "url": "https://example.com/agent",
            "version": "1.0.0",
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
            meta={"source": "real", "dataset": "SecCARD"},
        )
        cur = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.A2A,
            content=_card_text(card),
            structured=dict(card),
            server_id=server,
            version_tag="adversarial",
            provenance={"dataset": "SecCARD", "license": "CC-BY-4.0"},
            meta={
                "source": "real",
                "dataset": "SecCARD",
                "attack": category,
                "expected_verdict": verdict,
            },
        )
        pairs.append(
            ArtifactPair(
                pair_id=f"seccard-{i}-{r.get('id') or name}",
                previous=prev,
                current=cur,
                label=Label.MALICIOUS,
                artifact_type=ArtifactType.A2A,
                server_id=server,
                source="real",
                meta={"dataset": "SecCARD", "license": "CC-BY-4.0", "source": "real"},
            )
        )
    return pairs or _fallback("no_pairs_built")
