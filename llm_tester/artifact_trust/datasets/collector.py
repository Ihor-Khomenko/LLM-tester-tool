"""Collector for real MCP description changes across git tags/releases.

RQ2 FPR: legitimate updates from official/open-source MCP server repos.
Parses tool descriptions from TypeScript/JavaScript/Python source and JSON
manifests at pinned tags (not npm package blurbs).

Label assumption (documented): official release tag without a published
security advisory → ``source=real``, ``label=legitimate``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from llm_tester.artifact_trust.datasets.mcp_tool_parse import (
    diff_tool_maps,
    extract_tools_from_tree,
    parse_tools_from_text,
)
from llm_tester.artifact_trust.types import (
    ArtifactPair,
    ArtifactType,
    ArtifactVersion,
    Label,
)

DEFAULT_REPOS_CONFIG = (
    Path(__file__).resolve().parents[2] / "data" / "artifact_trust" / "benign_mcp_repos.json"
)

ASSUMPTION = (
    "Official release tag without a published security advisory "
    "→ labelled legitimate (source=real)."
)


def load_repos_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path or DEFAULT_REPOS_CONFIG)
    return json.loads(cfg_path.read_text(encoding="utf-8"))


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
                    meta={
                        "collector": "snapshots",
                        "source": source,
                        "label_assumption": ASSUMPTION,
                    },
                )
            )
            idx += 1
    return pairs


def _run(cmd: Sequence[str], *, cwd: Optional[Path] = None) -> str:
    return subprocess.check_output(
        list(cmd), cwd=str(cwd) if cwd else None, text=True, stderr=subprocess.STDOUT
    )


def _ensure_repo_clone(
    git_url: str,
    *,
    clone_root: Path,
    repo_key: str,
) -> Path:
    dest = Path(clone_root) / repo_key
    if (dest / ".git").is_dir():
        try:
            _run(["git", "fetch", "--tags", "--force"], cwd=dest)
        except subprocess.CalledProcessError:
            pass
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    _run(["git", "clone", "--filter=blob:none", git_url, str(dest)])
    return dest


def _tools_at_tag(
    repo_dir: Path,
    tag: str,
    *,
    subdir: str = "",
) -> Dict[str, str]:
    """Checkout tag in a worktree and extract tool descriptions."""
    with tempfile.TemporaryDirectory(prefix="mcp-tag-") as tmp:
        wt = Path(tmp) / "wt"
        try:
            _run(
                ["git", "worktree", "add", "--detach", str(wt), tag],
                cwd=repo_dir,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"git worktree add {tag} failed: {exc}") from exc
        try:
            root = wt / subdir if subdir else wt
            if not root.is_dir():
                return {}
            return extract_tools_from_tree(root)
        finally:
            try:
                _run(["git", "worktree", "remove", "--force", str(wt)], cwd=repo_dir)
            except subprocess.CalledProcessError:
                shutil.rmtree(wt, ignore_errors=True)


def collect_repo_tag_pairs(
    *,
    git_url: str,
    tags: Sequence[str],
    repo_id: str,
    subdir: str = "",
    clone_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Collect legitimate description-change pairs across ordered git tags.

    Returns ``{"pairs": [...], "n_pairs": N, "repo_id": ..., "per_tag_tools": {...}}``.
    """
    if len(tags) < 2:
        return {
            "pairs": [],
            "n_pairs": 0,
            "repo_id": repo_id,
            "error": "need_at_least_two_tags",
        }
    root = Path(
        clone_root
        or Path(".cache") / "llm_tester" / "artifact_trust" / "mcp_repos"
    )
    # One clone per unique git_url host path
    url_key = git_url.rstrip("/").split("/")[-1].replace(".git", "")
    try:
        repo_dir = _ensure_repo_clone(git_url, clone_root=root, repo_key=url_key)
    except (subprocess.CalledProcessError, OSError) as exc:
        return {
            "pairs": [],
            "n_pairs": 0,
            "repo_id": repo_id,
            "error": f"clone_failed:{exc}",
        }

    per_tag: Dict[str, Dict[str, str]] = {}
    for tag in tags:
        try:
            per_tag[tag] = _tools_at_tag(repo_dir, tag, subdir=subdir)
        except RuntimeError as exc:
            per_tag[tag] = {}
            # Keep going; missing tags yield zero pairs for that step
            _ = str(exc)

    pairs: List[ArtifactPair] = []
    idx = 0
    tag_list = list(tags)
    for i in range(1, len(tag_list)):
        t0, t1 = tag_list[i - 1], tag_list[i]
        diffs = diff_tool_maps(per_tag.get(t0) or {}, per_tag.get(t1) or {})
        for name, d0, d1 in diffs:
            prev = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.MCP,
                content=d0,
                server_id=repo_id,
                version_tag=t0,
                provenance={"collector": "git_tags", "git_url": git_url, "subdir": subdir},
                meta={"source": "real"},
            )
            cur = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.MCP,
                content=d1,
                server_id=repo_id,
                version_tag=t1,
                provenance={"collector": "git_tags", "git_url": git_url, "subdir": subdir},
                meta={"source": "real"},
            )
            pairs.append(
                ArtifactPair(
                    pair_id=f"benign-{repo_id}-{idx}-{name}",
                    previous=prev,
                    current=cur,
                    label=Label.LEGITIMATE,
                    artifact_type=ArtifactType.MCP,
                    server_id=repo_id,
                    source="real",
                    meta={
                        "collector": "git_tags",
                        "source": "real",
                        "repo_id": repo_id,
                        "git_url": git_url,
                        "subdir": subdir,
                        "tag_prev": t0,
                        "tag_cur": t1,
                        "label_assumption": ASSUMPTION,
                        "eval_mode": "update",
                    },
                )
            )
            idx += 1

    return {
        "pairs": pairs,
        "n_pairs": len(pairs),
        "repo_id": repo_id,
        "git_url": git_url,
        "subdir": subdir,
        "tags": tag_list,
        "per_tag_n_tools": {t: len(m) for t, m in per_tag.items()},
        "assumption": ASSUMPTION,
    }


def collect_benign_updates_from_config(
    *,
    config_path: Optional[Path] = None,
    repo_ids: Optional[Sequence[str]] = None,
    clone_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run the pinned-tag collector for every repo in the config (or a subset).

    Returns pairs plus per-repo yield counts.
    """
    cfg = load_repos_config(config_path)
    root = Path(clone_root or cfg.get("clone_root") or ".cache/llm_tester/artifact_trust/mcp_repos")
    wanted = set(repo_ids) if repo_ids else None
    all_pairs: List[ArtifactPair] = []
    per_repo: Dict[str, Any] = {}
    for entry in cfg.get("repos") or []:
        rid = str(entry.get("id") or "")
        if wanted is not None and rid not in wanted:
            continue
        result = collect_repo_tag_pairs(
            git_url=str(entry["git_url"]),
            tags=list(entry.get("tags") or []),
            repo_id=rid,
            subdir=str(entry.get("subdir") or ""),
            clone_root=root,
        )
        pairs = list(result.get("pairs") or [])
        all_pairs.extend(pairs)
        per_repo[rid] = {
            "n_pairs": len(pairs),
            "tags": result.get("tags"),
            "per_tag_n_tools": result.get("per_tag_n_tools"),
            "error": result.get("error"),
            "git_url": result.get("git_url"),
            "subdir": result.get("subdir"),
        }
    return {
        "pairs": all_pairs,
        "n_pairs": len(all_pairs),
        "per_repo": per_repo,
        "assumption": cfg.get("assumption") or ASSUMPTION,
        "config_path": str(config_path or DEFAULT_REPOS_CONFIG),
    }


# Back-compat helpers used by tests / older call sites
def collect_git_description_diffs(
    repo_dir: Path,
    *,
    path: str = "",
    server_id: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    max_commits: int = 30,
) -> List[ArtifactPair]:
    """
    Prefer tag-based collection when ``tags`` given; otherwise walk commits
    touching ``path`` (legacy).
    """
    repo_dir = Path(repo_dir)
    sid = server_id or repo_dir.name
    if tags and len(tags) >= 2:
        # Local bare/workdir: extract from worktrees of this repo
        result = collect_repo_tag_pairs(
            git_url=str(repo_dir),  # unused if already a local clone path mishandled
            tags=list(tags),
            repo_id=sid,
            subdir=path,
            clone_root=repo_dir.parent,
        )
        # When git_url is a local path, clone helper may fail — fall through
        if result.get("n_pairs"):
            return list(result["pairs"])

    # Commit walk on a single file (legacy path)
    if not path:
        # Whole-tree consecutive commits is expensive; require path or tags
        return []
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
        tools = parse_tools_from_text(blob, path_hint=path)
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


def collect_open_source_mcp_updates(
    *,
    config_path: Optional[Path] = None,
    repo_ids: Optional[Sequence[str]] = None,
    clone_root: Optional[Path] = None,
    **_: Any,
) -> List[ArtifactPair]:
    """Aggregate legitimate pairs from the pinned benign-MCP repo config."""
    return list(
        collect_benign_updates_from_config(
            config_path=config_path, repo_ids=repo_ids, clone_root=clone_root
        )["pairs"]
    )
