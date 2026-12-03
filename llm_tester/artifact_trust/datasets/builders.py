"""Build and persist Method 2 evaluation datasets as JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from llm_tester.artifact_trust.datasets.a2a import load_a2a_synthetic, load_seccard_pairs
from llm_tester.artifact_trust.datasets.generators import (
    generate_mcp_pairs,
    generate_skill_pairs,
)
from llm_tester.artifact_trust.datasets.mcptox import load_mcptox_pairs
from llm_tester.artifact_trust.datasets.skills import (
    load_do_not_mention_pairs,
    load_skills_synthetic,
)
from llm_tester.artifact_trust.datasets.split import split_pairs_by_server
from llm_tester.artifact_trust.types import ArtifactPair


def load_pairs_jsonl(path: Path) -> List[ArtifactPair]:
    pairs: List[ArtifactPair] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            pairs.append(ArtifactPair.from_dict(json.loads(line)))
    return pairs


def write_pairs_jsonl(path: Path, pairs: Iterable[ArtifactPair]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def build_all_datasets(
    out_dir: Path,
    *,
    seed: int = 12345,
    download: bool = False,
    include_synthetic: bool = True,
    mcptox_path: Optional[Path] = None,
    limit_per_source: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Materialise dataset JSONL files under ``out_dir``.

    By default builds synthetic MCP/SKILL/A2A sets (CI-safe). With
    ``download=True`` also attempts MCPTox / SecCARD / Do-Not-Mention fetches.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"datasets": {}, "seed": seed, "download": download}

    bundles: Dict[str, List[ArtifactPair]] = {}

    if include_synthetic:
        bundles["synthetic_mcp"] = generate_mcp_pairs(seed=seed)
        bundles["synthetic_skill"] = generate_skill_pairs(seed=seed + 1)
        bundles["synthetic_a2a"] = load_a2a_synthetic(seed=seed + 2)

    # MCPTox (malicious only) — optional download
    try:
        if download or mcptox_path:
            bundles["mcptox"] = load_mcptox_pairs(
                path=mcptox_path, download=download, limit=limit_per_source
            )
    except Exception as exc:
        manifest.setdefault("errors", []).append({"dataset": "mcptox", "error": str(exc)})

    # Skills / A2A optional downloads with synthetic fallback
    try:
        bundles["skills_do_not_mention"] = load_do_not_mention_pairs(
            download=download, limit=limit_per_source
        )
    except Exception as exc:
        bundles["skills_do_not_mention"] = load_skills_synthetic(
            n_malicious=20, n_legitimate=20, seed=seed + 3
        )
        manifest.setdefault("errors", []).append(
            {"dataset": "skills_do_not_mention", "error": str(exc), "fallback": "synthetic"}
        )

    try:
        bundles["a2a_seccard"] = load_seccard_pairs(
            download=download, limit=limit_per_source
        )
    except Exception as exc:
        bundles["a2a_seccard"] = load_a2a_synthetic(seed=seed + 4)
        manifest.setdefault("errors", []).append(
            {"dataset": "a2a_seccard", "error": str(exc), "fallback": "synthetic"}
        )

    # Combined + split
    all_pairs: List[ArtifactPair] = []
    for name, pairs in bundles.items():
        path = out_dir / f"{name}.jsonl"
        write_pairs_jsonl(path, pairs)
        manifest["datasets"][name] = {
            "path": str(path),
            "n": len(pairs),
            "n_malicious": sum(1 for p in pairs if p.label.value == "malicious"),
            "n_legitimate": sum(1 for p in pairs if p.label.value == "legitimate"),
        }
        all_pairs.extend(pairs)

    # Deduplicate by pair_id when combining
    seen = set()
    unique: List[ArtifactPair] = []
    for p in all_pairs:
        if p.pair_id in seen:
            continue
        seen.add(p.pair_id)
        unique.append(p)

    dev, test = split_pairs_by_server(unique, dev_frac=0.40, seed=seed)
    write_pairs_jsonl(out_dir / "all_dev.jsonl", dev)
    write_pairs_jsonl(out_dir / "all_test.jsonl", test)
    write_pairs_jsonl(out_dir / "all.jsonl", unique)
    manifest["combined"] = {
        "n": len(unique),
        "n_dev": len(dev),
        "n_test": len(test),
        "dev_path": str(out_dir / "all_dev.jsonl"),
        "test_path": str(out_dir / "all_test.jsonl"),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
