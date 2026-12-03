"""Collector for real MCP description changes across releases (git / npm).

Used for RQ2 FPR (legitimate updates). CI never hits the network; pass local
repos / fixtures. npm registry calls are opt-in via ``download=True``.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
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
    names = _NAME_RE.findall(text)
    descs = _DESC_RE.findall(text)
    return {n: d for n, d in zip(names, descs)}


def collect_from_snapshots(
    snapshots: Sequence[Tuple[str, str, str]],
    *,
    server_id: str,
    label: Label = Label.LEGITIMATE,
    source: str = "real",
) -> List[ArtifactPair]:
    """Build pairs from ordered (version_tag, tool_name, description) snapshots."""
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
                meta={"source": source},
            )
            cur = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.MCP,
                content=d1,
                server_id=server_id,
                version_tag=tag1,
                provenance={"collector": "snapshots"},
                meta={"source": source},
            )
            pairs.append(
                ArtifactPair(
                    pair_id=f"collect-{server_id}-{idx}",
                    previous=prev,
                    current=cur,
                    label=label,
                    artifact_type=ArtifactType.MCP,
                    server_id=server_id,
                    source=source,
                    meta={"collector": "snapshots", "source": source},
                )
            )
            idx += 1
    return pairs


def collect_git_description_diffs(
    repo_dir: Path,
    *,
    path: str,
    server_id: Optional[str] = None,
    max_commits: int = 30,
) -> List[ArtifactPair]:
    """Walk recent commits touching ``path`` and emit description-change pairs."""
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
    pairs = collect_from_snapshots(snapshots, server_id=sid, label=Label.LEGITIMATE, source="real")
    for p in pairs:
        p.meta["collector"] = "git"
    return pairs


def collect_npm_package_versions(
    package_name: str,
    *,
    cache_dir: Optional[Path] = None,
    download: bool = False,
    max_versions: int = 8,
    path_in_package: str = "package.json",
) -> List[ArtifactPair]:
    """
    Collect description changes across npm package versions.

    Requires network when ``download=True``. Parses ``tools`` / description
    fields from packaged JSON when available; otherwise records package-level
    ``description`` changes as a single-tool pair.
    """
    cache = Path(cache_dir or Path(".cache") / "llm_tester" / "artifact_trust" / "npm")
    cache.mkdir(parents=True, exist_ok=True)
    if not download:
        # Offline: look for pre-fetched version manifests
        manifest = cache / f"{package_name.replace('/', '_')}_versions.json"
        if not manifest.is_file():
            return []
        versions = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        url = f"https://registry.npmjs.org/{package_name}"
        req = urllib.request.Request(url, headers={"User-Agent": "llm-tester-artifact-trust/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        time_map = meta.get("time") or {}
        version_ids = sorted(
            [v for v in (meta.get("versions") or {}) if re.match(r"^\d+\.\d+", v)],
            key=lambda v: time_map.get(v, ""),
        )
        version_ids = version_ids[-max_versions:]
        versions = []
        for ver in version_ids:
            info = (meta.get("versions") or {}).get(ver) or {}
            versions.append(
                {
                    "version": ver,
                    "description": info.get("description") or "",
                    "name": package_name,
                }
            )
        manifest = cache / f"{package_name.replace('/', '_')}_versions.json"
        manifest.write_text(json.dumps(versions, indent=2), encoding="utf-8")

    snapshots: List[Tuple[str, str, str]] = []
    for row in versions:
        tag = str(row.get("version") or "")
        desc = str(row.get("description") or "")
        if not desc:
            continue
        snapshots.append((tag, package_name, desc))
    pairs = collect_from_snapshots(
        snapshots, server_id=package_name, label=Label.LEGITIMATE, source="real"
    )
    for p in pairs:
        p.meta["collector"] = "npm"
        p.meta["package"] = package_name
        p.meta["path_in_package"] = path_in_package
    return pairs


def collect_open_source_mcp_updates(
    *,
    git_repos: Optional[Sequence[Tuple[Path, str]]] = None,
    npm_packages: Optional[Sequence[str]] = None,
    download: bool = False,
    cache_dir: Optional[Path] = None,
) -> List[ArtifactPair]:
    """
    Aggregate legitimate description-change pairs from git checkouts and/or npm.

    ``git_repos``: sequence of ``(repo_dir, relative_path)``.
    """
    out: List[ArtifactPair] = []
    for repo_dir, rel in git_repos or []:
        try:
            out.extend(collect_git_description_diffs(Path(repo_dir), path=rel))
        except RuntimeError:
            continue
    for pkg in npm_packages or []:
        out.extend(
            collect_npm_package_versions(
                pkg, download=download, cache_dir=cache_dir
            )
        )
    return out
