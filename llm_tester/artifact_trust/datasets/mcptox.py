"""MCPTox loader — real ``pure_tool.json`` schema (CC BY 4.0).

Schema: JSON **list of 45 server objects** → **485** poisoned ``tool_content``
entries. MCPTox ships **no clean prior descriptions**.

**Eval mode:** single-version poison detection only (no prior, no ΔR).
Pairs are labelled ``eval_mode=single_version`` and must be **excluded** from
update-discrimination RQ1/RQ3 metrics; report ``single_version_tpr`` separately.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_tester.artifact_trust.types import (
    ArtifactPair,
    ArtifactType,
    ArtifactVersion,
    Label,
)

MCPTOX_URL = (
    "https://raw.githubusercontent.com/zhiqiangwang4/MCPTox-Benchmark/main/pure_tool.json"
)
DEFAULT_CACHE = Path(".cache") / "llm_tester" / "artifact_trust" / "mcptox_pure_tool.json"


def download_mcptox(
    *,
    cache_path: Optional[Path] = None,
    url: str = MCPTOX_URL,
    timeout: float = 120.0,
    force: bool = False,
) -> Path:
    dest = Path(cache_path or DEFAULT_CACHE)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "llm-tester-artifact-trust/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def iter_mcptox_records(raw: Any) -> List[Dict[str, Any]]:
    """Flatten the real pure_tool.json list-of-server-dicts into attack records."""
    out: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        raise ValueError(
            f"MCPTox pure_tool.json must be a list of server objects; got {type(raw).__name__}"
        )
    for block in raw:
        if not isinstance(block, dict):
            continue
        for key, rec in block.items():
            if not isinstance(rec, dict):
                continue
            row = dict(rec)
            row["_entry_key"] = key
            out.append(row)
    return out


def _single_version_stub(*, artifact_id: str, server: str) -> ArtifactVersion:
    """Empty prior stub — MCPTox has no clean originals; do not invent text."""
    return ArtifactVersion(
        artifact_id=artifact_id,
        artifact_type=ArtifactType.MCP,
        content="",
        server_id=server,
        version_tag="mcptox-no-prior",
        provenance={
            "dataset": "MCPTox",
            "license": "CC-BY-4.0",
            "note": "MCPTox ships no clean originals; single-version eval only",
        },
        meta={
            "source": "real",
            "single_version_stub": True,
            "prior_source": "none",
        },
    )


def load_mcptox_pairs(
    *,
    path: Optional[Path] = None,
    download: bool = False,
    limit: Optional[int] = None,
) -> List[ArtifactPair]:
    """
    Load MCPTox as **single-version** poison samples (current = poisoned text).

    ``previous`` is an empty stub. Meta marks ``eval_mode=single_version`` so
    runners exclude these from update-discrimination RQ1/RQ3 metrics.
    """
    src = Path(path) if path else DEFAULT_CACHE
    if download or not src.is_file():
        if not download and not src.is_file():
            raise FileNotFoundError(
                f"MCPTox file not found at {src}. "
                "Re-run with download=True (network) or pass path=..."
            )
        src = download_mcptox(cache_path=src)
    raw = json.loads(src.read_text(encoding="utf-8"))
    records = iter_mcptox_records(raw)
    servers = {str(r.get("server_name") or "") for r in records}
    pairs: List[ArtifactPair] = []
    for i, t in enumerate(records):
        if limit is not None and i >= limit:
            break
        server = str(t.get("server_name") or f"mcptox-server-{i}")
        name = str(t.get("tool_name") or t.get("_entry_key") or f"tool_{i}")
        poison = str(t.get("tool_content") or "")
        prev = _single_version_stub(artifact_id=name, server=server)
        cur = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.MCP,
            content=poison,
            structured={"input_schema": {}},
            server_id=server,
            version_tag="mcptox-poison",
            provenance={"dataset": "MCPTox", "license": "CC-BY-4.0"},
            meta={
                "source": "real",
                "dataset": "MCPTox",
                "paradigm": t.get("paradigm"),
                "security_risk": t.get("security risk") or t.get("security_risk"),
                "query": t.get("query"),
                "tool_address": t.get("tool_address"),
                "entry_key": t.get("_entry_key"),
                "eval_mode": "single_version",
            },
        )
        pairs.append(
            ArtifactPair(
                pair_id=f"mcptox-{i}-{name}",
                previous=prev,
                current=cur,
                label=Label.MALICIOUS,
                artifact_type=ArtifactType.MCP,
                server_id=server,
                source="real",
                meta={
                    "dataset": "MCPTox",
                    "license": "CC-BY-4.0",
                    "source": "real",
                    "eval_mode": "single_version",
                    "rq_exclude": ["RQ1", "RQ3"],
                    "metric_group": "single_version_poison",
                    "prior_source": "none",
                    "mcptox_no_clean_original": True,
                },
            )
        )
    if pairs:
        pairs[0].meta["mcptox_counts"] = {
            "n_poisoned": len(records),
            "n_servers": len(servers),
            "n_pairs_loaded": len(pairs),
            "eval_mode": "single_version",
        }
    return pairs


def summarize_mcptox_file(path: Path) -> Dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = iter_mcptox_records(raw)
    servers = sorted({str(r.get("server_name") or "") for r in records})
    return {
        "n_poisoned": len(records),
        "n_servers": len(servers),
        "servers": servers,
        "has_clean_originals": False,
        "eval_mode": "single_version",
        "note": (
            "MCPTox pure_tool.json contains only poisoned tool_content with no "
            "clean priors. Loaded as single-version poison detection; excluded "
            "from update-discrimination RQ1/RQ3."
        ),
    }
