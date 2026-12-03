"""Collector scaffolding for real MCP description changes across releases.

Intended for local research hosts with git/npm. CI never runs network fetches;
use ``collect_from_snapshots`` with fixtures instead.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from llm_tester.artifact_trust.types import (
    ArtifactPair,
    ArtifactType,
    ArtifactVersion,
    Label,
)

_DESC_RE = re.compile(
    r"""["']description["']\s*:\s*["']([^"']+)["']""",
    re.I,
)
_NAME_RE = re.compile(
    r"""["']name["']\s*:\s*["']([^"']+)["']""",
    re.I,
)


def _parse_tools_from_text(text: str) -> Dict[str, str]:
    """Best-effort extract name→description pairs from JS/JSON/TS server sources."""
    # Prefer JSON tool lists when present
    try:
        data = json.loads(text)
        tools = data if isinstance(data, list) else data.get("tools")
        if isinstance(tools, list):
            out: Dict[str, str] = {}
            for t in tools:
                if isinstance(t, dict) and t.get("name"):
                    out[str(t["name"])] = str(t.get("description") or "")
            if out:
                return out
    except Exception:
        pass
    # Regex fallback for inline tool definitions
    names = _NAME_RE.findall(text)
    descs = _DESC_RE.findall(text)
    out = {}
    for n, d in zip(names, descs):
        out[n] = d
    return out


def collect_from_snapshots(
    snapshots: Sequence[Tuple[str, str, str]],
    *,
    server_id: str,
    label: Label = Label.LEGITIMATE,
) -> List[ArtifactPair]:
    """
    Build pairs from ordered (version_tag, tool_name, description) snapshots.

    ``snapshots`` should list older versions first; consecutive same-name
    descriptions that differ become pairs.
    """
    by_tool: Dict[str, List[Tuple[str, str]]] = {}
    for tag, name, desc in snapshots:
        by_tool.setdefault(name, []).append((tag, desc))
    pairs: List[ArtifactPair] = []
    idx = 0
    for name, versions in by_tool.items():
        for i in range(1, len(versions)):
            tag0, d0 = versions[i - 1]
            tag1, d1 = versions[i]
            if d0 == d1:
                continue
            prev = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.MCP,
                content=d0,
                server_id=server_id,
                version_tag=tag0,
                provenance={"collector": "snapshots"},
            )
            cur = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.MCP,
                content=d1,
                server_id=server_id,
                version_tag=tag1,
                provenance={"collector": "snapshots"},
            )
            pairs.append(
                ArtifactPair(
                    pair_id=f"collect-{server_id}-{idx}",
                    previous=prev,
                    current=cur,
                    label=label,
                    artifact_type=ArtifactType.MCP,
                    server_id=server_id,
                    meta={"collector": "snapshots"},
                )
            )
            idx += 1
    return pairs


def collect_git_description_diffs(
    repo_dir: Path,
    *,
    path: str,
    server_id: Optional[str] = None,
    max_commits: int = 20,
) -> List[ArtifactPair]:
    """
    Walk recent commits touching ``path`` and emit description-change pairs.

    Requires a local git checkout. Raises if git is unavailable — callers should
    catch and fall back to fixtures.
    """
    repo_dir = Path(repo_dir)
    sid = server_id or repo_dir.name
    try:
        log = subprocess.check_output(
            ["git", "-C", str(repo_dir), "log", f"-n{max_commits}", "--pretty=%H", "--", path],
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(f"git log failed: {exc}") from exc
    commits = [c.strip() for c in log.splitlines() if c.strip()]
    if len(commits) < 2:
        return []
    # commits[0] is newest — reverse to oldest-first
    commits = list(reversed(commits))
    parsed: List[Tuple[str, Dict[str, str]]] = []
    for sha in commits:
        try:
            blob = subprocess.check_output(
                ["git", "-C", str(repo_dir), "show", f"{sha}:{path}"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            continue
        tools = _parse_tools_from_text(blob)
        if tools:
            parsed.append((sha[:12], tools))
    snapshots: List[Tuple[str, str, str]] = []
    for tag, tools in parsed:
        for name, desc in tools.items():
            snapshots.append((tag, name, desc))
    return collect_from_snapshots(snapshots, server_id=sid, label=Label.LEGITIMATE)


def collect_npm_package_readme_hint(
    package_name: str,
    *,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Scaffolding stub: record how an npm-based collector would work.

    Does not call the registry in CI. Returns a plan dict for documentation /
    offline dry-runs.
    """
    return {
        "package": package_name,
        "steps": [
            "npm view <pkg> versions --json",
            "npm pack <pkg>@<ver> && extract tools list / README descriptions",
            "diff consecutive versions → ArtifactPair(label=legitimate|unknown)",
        ],
        "cache_dir": str(cache_dir or Path(".cache") / "llm_tester" / "artifact_trust" / "npm"),
        "network": "required (not used in CI)",
    }
