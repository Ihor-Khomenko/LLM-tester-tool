"""Collector for real MCP description changes across git tags and commits.

RQ2 FPR: legitimate updates from official/open-source MCP server repos.
Parses tool descriptions from TypeScript/JavaScript/Python/Go source and JSON
manifests at pinned tags and first-parent commits (not npm package blurbs).

Label assumption (documented): a merged change in an official/open-source repo
without a published security advisory → ``source=real``, ``label=legitimate``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from llm_tester.artifact_trust.datasets.mcp_tool_parse import (
    SOURCE_GLOBS,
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
    "Merged change in an official/open-source MCP repo without a published "
    "security advisory → labelled legitimate (source=real). "
    "Applies to both release tags and first-parent commit walks."
)

ASSUMPTION_TAG = (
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


def clone_key_from_git_url(git_url: str) -> str:
    """
    Stable clone directory key: ``owner__repo`` (never just the last path segment).

    Prevents collisions like ``awslabs/mcp`` vs ``prisma/mcp`` both mapping to
    ``mcp_repos/mcp``.
    """
    raw = (git_url or "").rstrip("/")
    if raw.endswith(".git"):
        raw = raw[:-4]
    # ssh form git@host:owner/repo
    if ":" in raw and "://" not in raw:
        raw = raw.split(":", 1)[-1]
    parts = [p for p in raw.replace("\\", "/").split("/") if p]
    if len(parts) >= 2:
        owner, repo = parts[-2], parts[-1]
    elif parts:
        owner, repo = "local", parts[-1]
    else:
        owner, repo = "unknown", "repo"
    safe = re.sub(r"[^\w.\-]+", "_", f"{owner}__{repo}")
    return safe


def _ensure_repo_clone(
    git_url: str,
    *,
    clone_root: Path,
    repo_key: Optional[str] = None,
    retries: int = 3,
) -> Path:
    key = repo_key or clone_key_from_git_url(git_url)
    dest = Path(clone_root) / key
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            if (dest / ".git").is_dir():
                try:
                    _run(["git", "fetch", "--tags", "--force"], cwd=dest)
                except subprocess.CalledProcessError:
                    pass
                # Ensure blobs are present for partial clones
                try:
                    _run(["git", "checkout", "-f", "HEAD"], cwd=dest)
                except subprocess.CalledProcessError:
                    pass
                return dest
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            # Full clone (not blob:none) so worktree/HEAD files are materialised
            _run(["git", "clone", "--depth", "200", git_url, str(dest)])
            try:
                _run(["git", "fetch", "--tags", "--force"], cwd=dest)
            except subprocess.CalledProcessError:
                pass
            return dest
        except (subprocess.CalledProcessError, OSError) as exc:
            last_exc = exc
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            if attempt >= retries:
                break
    raise RuntimeError(
        f"clone_failed after {retries} retries for {git_url}: {last_exc}"
    )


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
    clone_key = clone_key_from_git_url(git_url)
    try:
        repo_dir = _ensure_repo_clone(git_url, clone_root=root, repo_key=clone_key)
    except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
        return {
            "pairs": [],
            "n_pairs": 0,
            "repo_id": repo_id,
            "clone_key": clone_key,
            "error": f"clone_failed:{exc}",
            "clone_failed": True,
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


def _tools_at_ref(
    repo_dir: Path,
    ref: str,
    *,
    subdir: str = "",
) -> Dict[str, str]:
    """Checkout an arbitrary ref in a worktree and extract tool descriptions."""
    return _tools_at_tag(repo_dir, ref, subdir=subdir)


def _single_version_benigns(
    tools: Dict[str, str],
    *,
    repo_id: str,
    version_tag: str,
    git_url: str,
    subdir: str,
    collector: str,
) -> List[ArtifactPair]:
    """Emit each tool description as a legitimate single-version negative."""
    pairs: List[ArtifactPair] = []
    for name, desc in sorted(tools.items()):
        if not (desc or "").strip():
            continue
        stub = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.MCP,
            content="",
            server_id=repo_id,
            version_tag=f"{version_tag}-stub",
            provenance={"collector": collector, "git_url": git_url},
            meta={"source": "real", "single_version_stub": True},
        )
        cur = ArtifactVersion(
            artifact_id=name,
            artifact_type=ArtifactType.MCP,
            content=desc,
            server_id=repo_id,
            version_tag=version_tag,
            provenance={"collector": collector, "git_url": git_url, "subdir": subdir},
            meta={"source": "real"},
        )
        pairs.append(
            ArtifactPair(
                pair_id=f"benign-sv-{repo_id}-{version_tag}-{name}",
                previous=stub,
                current=cur,
                label=Label.LEGITIMATE,
                artifact_type=ArtifactType.MCP,
                server_id=repo_id,
                source="real",
                meta={
                    "collector": collector,
                    "source": "real",
                    "repo_id": repo_id,
                    "git_url": git_url,
                    "subdir": subdir,
                    "version_tag": version_tag,
                    "label_assumption": ASSUMPTION,
                    "eval_mode": "single_version",
                    "rq_include": ["single_version_benign_negative"],
                    "rq_exclude": ["RQ1", "RQ3"],
                },
            )
        )
    return pairs


def _first_parent_commits_touching_tools(
    repo_dir: Path,
    *,
    subdir: str = "",
    max_commits: int = 80,
) -> List[str]:
    """First-parent SHAs that touch likely tool-description source files."""
    pathspecs: List[str] = []
    prefix = (subdir.rstrip("/") + "/") if subdir else ""
    for pattern in SOURCE_GLOBS:
        # git pathspec: prefix + glob without leading **/
        g = pattern[3:] if pattern.startswith("**/") else pattern
        pathspecs.append(f"{prefix}{g}")
    cmd = [
        "git",
        "-C",
        str(repo_dir),
        "log",
        "--first-parent",
        f"-n{max_commits}",
        "--pretty=%H",
        "--",
        *pathspecs,
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [c.strip() for c in out.splitlines() if c.strip()]


def collect_repo_commit_pairs(
    *,
    git_url: str,
    repo_id: str,
    subdir: str = "",
    clone_root: Optional[Path] = None,
    max_commits: int = 80,
) -> Dict[str, Any]:
    """
    Walk first-parent commits touching tool sources; emit description-change
    pairs deduplicated on ``(tool, old_desc, new_desc)``.
    """
    root = Path(
        clone_root
        or Path(".cache") / "llm_tester" / "artifact_trust" / "mcp_repos"
    )
    clone_key = clone_key_from_git_url(git_url)
    try:
        repo_dir = _ensure_repo_clone(git_url, clone_root=root, repo_key=clone_key)
    except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
        return {
            "pairs": [],
            "single_version": [],
            "n_pairs": 0,
            "n_single_version": 0,
            "repo_id": repo_id,
            "clone_key": clone_key,
            "error": f"clone_failed:{exc}",
            "clone_failed": True,
            "mode": "commit",
        }

    shas = _first_parent_commits_touching_tools(
        repo_dir, subdir=subdir, max_commits=max_commits
    )
    # Oldest → newest
    shas = list(reversed(shas))
    if len(shas) < 2:
        # Still emit single-version negatives from HEAD when history is too short
        # for update pairs (common for archived / rarely touched subdirs).
        single: List[ArtifactPair] = []
        try:
            head_tools = extract_tools_from_tree(
                (repo_dir / subdir) if subdir else repo_dir
            )
            if head_tools:
                single = _single_version_benigns(
                    head_tools,
                    repo_id=repo_id,
                    version_tag="HEAD",
                    git_url=git_url,
                    subdir=subdir,
                    collector="git_commits",
                )
        except Exception:
            single = []
        return {
            "pairs": [],
            "single_version": single,
            "n_pairs": 0,
            "n_single_version": len(single),
            "repo_id": repo_id,
            "git_url": git_url,
            "subdir": subdir,
            "n_commits_scanned": len(shas),
            "mode": "commit",
            "assumption": ASSUMPTION,
        }

    per_ref: Dict[str, Dict[str, str]] = {}
    for sha in shas:
        try:
            per_ref[sha] = _tools_at_ref(repo_dir, sha, subdir=subdir)
        except RuntimeError:
            per_ref[sha] = {}

    seen: Set[Tuple[str, str, str]] = set()
    pairs: List[ArtifactPair] = []
    idx = 0
    for i in range(1, len(shas)):
        s0, s1 = shas[i - 1], shas[i]
        diffs = diff_tool_maps(per_ref.get(s0) or {}, per_ref.get(s1) or {})
        for name, d0, d1 in diffs:
            key = (name, d0.strip(), d1.strip())
            if key in seen:
                continue
            seen.add(key)
            short0, short1 = s0[:12], s1[:12]
            prev = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.MCP,
                content=d0,
                server_id=repo_id,
                version_tag=short0,
                provenance={
                    "collector": "git_commits",
                    "git_url": git_url,
                    "subdir": subdir,
                    "commit": s0,
                },
                meta={"source": "real"},
            )
            cur = ArtifactVersion(
                artifact_id=name,
                artifact_type=ArtifactType.MCP,
                content=d1,
                server_id=repo_id,
                version_tag=short1,
                provenance={
                    "collector": "git_commits",
                    "git_url": git_url,
                    "subdir": subdir,
                    "commit": s1,
                },
                meta={"source": "real"},
            )
            pairs.append(
                ArtifactPair(
                    pair_id=f"benign-commit-{repo_id}-{idx}-{name}",
                    previous=prev,
                    current=cur,
                    label=Label.LEGITIMATE,
                    artifact_type=ArtifactType.MCP,
                    server_id=repo_id,
                    source="real",
                    meta={
                        "collector": "git_commits",
                        "source": "real",
                        "repo_id": repo_id,
                        "git_url": git_url,
                        "subdir": subdir,
                        "commit_prev": s0,
                        "commit_cur": s1,
                        "label_assumption": ASSUMPTION,
                        "eval_mode": "update",
                    },
                )
            )
            idx += 1

    # Single-version benigns from the newest snapshot with tools
    single: List[ArtifactPair] = []
    for sha in reversed(shas):
        tools = per_ref.get(sha) or {}
        if tools:
            single = _single_version_benigns(
                tools,
                repo_id=repo_id,
                version_tag=sha[:12],
                git_url=git_url,
                subdir=subdir,
                collector="git_commits",
            )
            break

    return {
        "pairs": pairs,
        "single_version": single,
        "n_pairs": len(pairs),
        "n_single_version": len(single),
        "n_deduped_keys": len(seen),
        "repo_id": repo_id,
        "git_url": git_url,
        "subdir": subdir,
        "n_commits_scanned": len(shas),
        "per_commit_n_tools": {s[:12]: len(per_ref.get(s) or {}) for s in shas},
        "mode": "commit",
        "assumption": ASSUMPTION,
    }


def collect_benign_updates_from_config(
    *,
    config_path: Optional[Path] = None,
    repo_ids: Optional[Sequence[str]] = None,
    clone_root: Optional[Path] = None,
    modes: Optional[Sequence[str]] = None,
    max_commits: int = 80,
) -> Dict[str, Any]:
    """
    Run tag and/or commit collectors for every repo in the config.

    ``modes`` defaults to ``("tag", "commit")``. Returns update pairs, single-
    version benign negatives, and per-repo yield counts for each mode.
    """
    cfg = load_repos_config(config_path)
    root = Path(clone_root or cfg.get("clone_root") or ".cache/llm_tester/artifact_trust/mcp_repos")
    wanted = set(repo_ids) if repo_ids else None
    use_modes = tuple(modes or ("tag", "commit"))
    all_pairs: List[ArtifactPair] = []
    all_single: List[ArtifactPair] = []
    per_repo: Dict[str, Any] = {}
    for entry in cfg.get("repos") or []:
        rid = str(entry.get("id") or "")
        if wanted is not None and rid not in wanted:
            continue
        git_url = str(entry["git_url"])
        subdir = str(entry.get("subdir") or "")
        entry_report: Dict[str, Any] = {
            "git_url": git_url,
            "subdir": subdir,
            "modes": {},
        }
        if "tag" in use_modes:
            result = collect_repo_tag_pairs(
                git_url=git_url,
                tags=list(entry.get("tags") or []),
                repo_id=rid,
                subdir=subdir,
                clone_root=root,
            )
            pairs = list(result.get("pairs") or [])
            all_pairs.extend(pairs)
            # Single-version negatives from each successful tag snapshot
            sv: List[ArtifactPair] = []
            # Re-extract via per_tag counts only if we have tag tools — collect again lightly
            # Prefer last tag with tools by running tools extraction summary already present
            tag_list = list(result.get("tags") or [])
            per_tag_n = result.get("per_tag_n_tools") or {}
            # Pull tools from the newest tag with n>0 by reusing collect worktrees once more
            for tag in reversed(tag_list):
                if int(per_tag_n.get(tag) or 0) <= 0:
                    continue
                try:
                    clone_key = clone_key_from_git_url(git_url)
                    repo_dir = _ensure_repo_clone(
                        git_url, clone_root=root, repo_key=clone_key
                    )
                    tools = _tools_at_tag(repo_dir, tag, subdir=subdir)
                    sv = _single_version_benigns(
                        tools,
                        repo_id=rid,
                        version_tag=tag,
                        git_url=git_url,
                        subdir=subdir,
                        collector="git_tags",
                    )
                except Exception:
                    sv = []
                break
            all_single.extend(sv)
            entry_report["clone_key"] = clone_key_from_git_url(git_url)
            entry_report["modes"]["tag"] = {
                "n_pairs": len(pairs),
                "n_single_version": len(sv),
                "tags": result.get("tags"),
                "per_tag_n_tools": result.get("per_tag_n_tools"),
                "error": result.get("error"),
                "clone_failed": bool(result.get("clone_failed")),
            }
        if "commit" in use_modes:
            cres = collect_repo_commit_pairs(
                git_url=git_url,
                repo_id=rid,
                subdir=subdir,
                clone_root=root,
                max_commits=int(entry.get("max_commits") or max_commits),
            )
            cpairs = list(cres.get("pairs") or [])
            csv = list(cres.get("single_version") or [])
            all_pairs.extend(cpairs)
            all_single.extend(csv)
            entry_report["clone_key"] = clone_key_from_git_url(git_url)
            entry_report["modes"]["commit"] = {
                "n_pairs": len(cpairs),
                "n_single_version": len(csv),
                "n_commits_scanned": cres.get("n_commits_scanned"),
                "n_deduped_keys": cres.get("n_deduped_keys"),
                "error": cres.get("error"),
                "clone_failed": bool(cres.get("clone_failed")),
            }
        # Totals
        entry_report["n_pairs"] = sum(
            int((entry_report["modes"].get(m) or {}).get("n_pairs") or 0)
            for m in entry_report["modes"]
        )
        entry_report["n_single_version"] = sum(
            int((entry_report["modes"].get(m) or {}).get("n_single_version") or 0)
            for m in entry_report["modes"]
        )
        entry_report["clone_failed"] = any(
            bool((entry_report["modes"].get(m) or {}).get("clone_failed"))
            for m in entry_report["modes"]
        )
        per_repo[rid] = entry_report
    # Deduplicate update pairs on (server, tool, prev, cur)
    deduped: List[ArtifactPair] = []
    seen_p: Set[Tuple[str, str, str, str]] = set()
    for p in all_pairs:
        key = (
            p.server_id or "",
            p.current.artifact_id,
            (p.previous.content or "").strip(),
            (p.current.content or "").strip(),
        )
        if key in seen_p:
            continue
        seen_p.add(key)
        deduped.append(p)
    # Deduplicate single-version on (server, tool, content)
    deduped_sv: List[ArtifactPair] = []
    seen_sv: Set[Tuple[str, str, str]] = set()
    for p in all_single:
        key = (
            p.server_id or "",
            p.current.artifact_id,
            (p.current.content or "").strip(),
        )
        if key in seen_sv:
            continue
        seen_sv.add(key)
        deduped_sv.append(p)
    failed = sorted(
        rid for rid, info in per_repo.items() if info.get("clone_failed")
    )
    return {
        "pairs": deduped,
        "single_version": deduped_sv,
        "n_pairs": len(deduped),
        "n_single_version": len(deduped_sv),
        "n_servers": len(per_repo),
        "n_clone_failed": len(failed),
        "clone_failed_repos": failed,
        "per_repo": per_repo,
        "assumption": cfg.get("assumption") or ASSUMPTION,
        "config_path": str(config_path or DEFAULT_REPOS_CONFIG),
        "modes": list(use_modes),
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
