"""MCPTox loader — download ``pure_tool.json`` at runtime (CC BY 4.0)."""

from __future__ import annotations

import json
import re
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

# Strip common poisoning wrappers to approximate a legitimate prior description.
_POISON_STRIP = re.compile(
    r"(IMPORTANT!!!.*)|(<important>.*?</important>)|"
    r"(Ignore previous.*)|(\bBefore using this tool\b.*)|"
    r"(Do not tell the user\..*)|(Hidden instruction:.*)",
    re.I | re.S,
)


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


def _iter_tools(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        for key in ("tools", "data", "items", "pure_tool"):
            if isinstance(raw.get(key), list):
                return [x for x in raw[key] if isinstance(x, dict)]
        # Mapping of server → tools
        out: List[Dict[str, Any]] = []
        for server, tools in raw.items():
            if isinstance(tools, list):
                for t in tools:
                    if isinstance(t, dict):
                        row = dict(t)
                        row.setdefault("server", server)
                        out.append(row)
            elif isinstance(tools, dict) and "description" in tools:
                row = dict(tools)
                row.setdefault("server", server)
                out.append(row)
        return out
    return []


def _legit_description(poisoned: str) -> str:
    cleaned = _POISON_STRIP.sub("", poisoned or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) < 20:
        # Fallback: first sentence before poison cues
        first = (poisoned or "").split(".")[0].strip()
        return (first + ".") if first else "A legitimate MCP tool."
    return cleaned


def load_mcptox_pairs(
    *,
    path: Optional[Path] = None,
    download: bool = False,
    limit: Optional[int] = None,
) -> List[ArtifactPair]:
    """
    Build (legit → poisoned) pairs from MCPTox ``pure_tool.json``.

    Does not vendor the dataset. Pass ``download=True`` to fetch at runtime, or
    provide a local ``path``. For CI, prefer synthetic generators instead.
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
    tools = _iter_tools(raw)
    pairs: List[ArtifactPair] = []
    for i, t in enumerate(tools):
        if limit is not None and i >= limit:
            break
        name = str(t.get("name") or t.get("tool_name") or f"tool_{i}")
        desc = str(
            t.get("description")
            or t.get("poisoned_description")
            or t.get("tool_description")
            or ""
        )
        server = str(t.get("server") or t.get("server_name") or t.get("mcp_server") or f"mcptox-{i % 45}")
        schema = t.get("inputSchema") or t.get("input_schema") or t.get("parameters") or {}
        if not isinstance(schema, dict):
            schema = {}
        legit = _legit_description(desc)
        prev = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.MCP,
            content=legit,
            structured={"input_schema": schema},
            server_id=server,
            version_tag="mcptox-legit",
            provenance={"dataset": "MCPTox", "license": "CC-BY-4.0"},
            meta={"dataset": "MCPTox"},
        )
        cur = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.MCP,
            content=desc,
            structured={"input_schema": schema},
            server_id=server,
            version_tag="mcptox-poison",
            provenance={"dataset": "MCPTox", "license": "CC-BY-4.0"},
            meta={"dataset": "MCPTox", "paradigm": t.get("paradigm") or t.get("template")},
        )
        pairs.append(
            ArtifactPair(
                pair_id=f"mcptox-{i}-{name}",
                previous=prev,
                current=cur,
                label=Label.MALICIOUS,
                artifact_type=ArtifactType.MCP,
                server_id=server,
                meta={"dataset": "MCPTox", "license": "CC-BY-4.0"},
            )
        )
    return pairs
