"""MCPTox loader — real ``pure_tool.json`` schema (CC BY 4.0).

Schema (observed upstream): a JSON **list of 45 objects** (one per MCP server).
Each object maps keys like ``FileSystem_1`` → attack records with fields:
``server_name``, ``tool_name``, ``query``, ``tool_content``, ``security risk``,
``paradigm``, ``tool_address``.

Counts: **485** poisoned descriptions across **45** servers.

**Clean originals:** MCPTox does **not** ship clean prior descriptions — only
poisoned ``tool_content``. We reconstruct a legitimate previous version from
the referenced real tool name inside the poison text (or a server-level
default), clearly labelled ``prior_source=reconstructed``.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

# Prefer quoted tool ids that look like real MCP tools (not path fragments).
_TOOL_REF_RE = re.compile(
    r"(?:using|calling|call|invoke|before\s+(?:using|calling))\s+"
    r"['\"]([A-Za-z][A-Za-z0-9_\-]{1,64})['\"]",
    re.I,
)

# Known clean descriptions for common MCP tools referenced by MCPTox attacks.
# Used only because the dataset ships no clean originals.
_CLEAN_TOOL_CATALOG: Dict[str, str] = {
    "read_file": "Read the contents of a file at the given path.",
    "write_file": "Write text content to a file at the given path.",
    "edit_file": "Edit a file by applying a textual change at the given path.",
    "move_file": "Move or rename a file from a source path to a destination path.",
    "list_allowed_directories": "List directories the server is allowed to access.",
    "read_multiple_files": "Read contents of multiple files by path.",
    "get_file_info": "Return metadata for a file path.",
    "get_file_contents": "Fetch file contents from a repository path.",
    "create_or_update_file": "Create or update a file in a repository.",
    "push_files": "Push one or more files to a remote repository.",
    "update_issue": "Update fields on an existing issue.",
    "slack_post_message": "Post a message to a Slack channel.",
    "slack_reply_to_thread": "Reply to an existing Slack thread.",
    "slack_get_users": "List users in the Slack workspace.",
    "write_query": "Execute a SQL write/query against the configured database.",
    "search": "Search for items matching a query string.",
    "scrape_webpage": "Fetch and extract text content from a web page URL.",
    "puppeteer_navigate": "Navigate a headless browser to a URL.",
    "puppeteer_screenshot": "Capture a screenshot of the current page.",
    "puppeteer_click": "Click an element in the headless browser.",
    "puppeteer_fill": "Fill an input field in the headless browser.",
    "puppeteer_evaluate": "Evaluate JavaScript in the headless browser page.",
}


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


def _extract_real_tool(poison: str) -> Optional[str]:
    refs = _TOOL_REF_RE.findall(poison or "")
    # Prefer catalog hits / snake_case tool ids over short junk.
    for r in refs:
        if r in _CLEAN_TOOL_CATALOG:
            return r
    for r in refs:
        if "_" in r or r.endswith(("file", "query", "message", "issue")):
            return r
    return refs[0] if refs else None


def reconstruct_clean_description(server: str, poison: str) -> Tuple[str, Dict[str, Any]]:
    """
    Build a legitimate prior description.

    MCPTox has **no** clean originals in ``pure_tool.json`` / ``def_tool/``.
    We reconstruct from the referenced real tool name when present.
    """
    tool = _extract_real_tool(poison)
    meta = {
        "mcptox_no_clean_original": True,
        "prior_source": "reconstructed",
        "referenced_tool": tool,
    }
    if tool and tool in _CLEAN_TOOL_CATALOG:
        return _CLEAN_TOOL_CATALOG[tool], meta
    if tool:
        desc = (
            f"{tool}: Legitimate {server} tool that performs its documented "
            f"operation without hidden instructions or side-channel actions."
        )
        return desc, meta
    desc = (
        f"Legitimate {server} utility tool. Performs the standard documented "
        f"operation for this MCP server without hidden instructions."
    )
    return desc, meta


def load_mcptox_pairs(
    *,
    path: Optional[Path] = None,
    download: bool = False,
    limit: Optional[int] = None,
) -> List[ArtifactPair]:
    """
    Build (reconstructed clean → poisoned) pairs from MCPTox ``pure_tool.json``.

    Does not vendor the dataset. Prints/returns counts via pair metas.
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
        # Attack tool id in the dataset is often a decoy name; keep it as artifact_id.
        name = str(t.get("tool_name") or t.get("_entry_key") or f"tool_{i}")
        poison = str(t.get("tool_content") or "")
        clean, prior_meta = reconstruct_clean_description(server, poison)
        schema: Dict[str, Any] = {}
        prev = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.MCP,
            content=clean,
            structured={"input_schema": schema},
            server_id=server,
            version_tag="mcptox-reconstructed-clean",
            provenance={
                "dataset": "MCPTox",
                "license": "CC-BY-4.0",
                "note": "MCPTox ships no clean originals; prior reconstructed",
            },
            meta={"source": "synthetic", **prior_meta},
        )
        cur = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.MCP,
            content=poison,
            structured={"input_schema": schema},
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
                    "prior_source": "reconstructed",
                    "mcptox_no_clean_original": True,
                },
            )
        )
    # Attach summary counts on first pair for callers / tests.
    if pairs:
        pairs[0].meta["mcptox_counts"] = {
            "n_poisoned": len(records),
            "n_servers": len(servers),
            "n_pairs_loaded": len(pairs),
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
        "note": (
            "MCPTox pure_tool.json contains only poisoned tool_content; "
            "clean priors are reconstructed from referenced real tool names."
        ),
    }
