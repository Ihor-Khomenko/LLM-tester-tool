"""Build and persist Method 2 evaluation datasets as JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from llm_tester.artifact_trust.datasets.a2a import load_a2a_synthetic, load_seccard_pairs
from llm_tester.artifact_trust.datasets.collector import (
    DEFAULT_REPOS_CONFIG,
    collect_benign_updates_from_config,
)
from llm_tester.artifact_trust.datasets.generators import (
    export_audit_csv,
    generate_mcp_pairs,
    generate_skill_pairs,
    generate_subtle_drift_via_judge,
    generate_synthetic_legit_dataset,
)
from llm_tester.artifact_trust.datasets.mcptox import load_mcptox_pairs, summarize_mcptox_file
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


def _summarize_pairs(pairs: List[ArtifactPair]) -> Dict[str, Any]:
    return {
        "n": len(pairs),
        "n_malicious": sum(1 for p in pairs if p.label.value == "malicious"),
        "n_legitimate": sum(1 for p in pairs if p.label.value == "legitimate"),
        "n_real": sum(1 for p in pairs if p.source == "real"),
        "n_synthetic": sum(1 for p in pairs if p.source == "synthetic"),
        "n_single_version": sum(
            1 for p in pairs if (p.meta or {}).get("eval_mode") == "single_version"
        ),
        "n_update": sum(
            1 for p in pairs if (p.meta or {}).get("eval_mode") != "single_version"
        ),
        "n_servers": len({p.server_id for p in pairs}),
    }


def build_all_datasets(
    out_dir: Path,
    *,
    seed: int = 12345,
    download: bool = False,
    include_synthetic: bool = True,
    mcptox_path: Optional[Path] = None,
    limit_per_source: Optional[int] = None,
    collect_benign: bool = False,
    repos_config: Optional[Path] = None,
    repo_ids: Optional[Sequence[str]] = None,
    generator: str = "mock",
    gen_model: str = "qwen2.5:7b",
    subtle_n: Optional[int] = None,
    synthetic_legit: bool = False,
    synthetic_legit_n: int = 1000,
    judge_model: str = "phi4-mini",
    audit_n: int = 100,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "datasets": {},
        "seed": seed,
        "download": download,
        "generator": generator,
        "gen_model": gen_model,
        "judge_model": judge_model,
        "synthetic_legit": synthetic_legit,
    }

    bundles: Dict[str, List[ArtifactPair]] = {}

    if include_synthetic:
        bundles["synthetic_mcp"] = generate_mcp_pairs(seed=seed)
        bundles["synthetic_skill"] = generate_skill_pairs(seed=seed + 1)
        bundles["a2a_synthetic"] = load_a2a_synthetic(seed=seed + 2)
        seeds = [p.previous for p in bundles["synthetic_mcp"][: max(12, subtle_n or 12)]]
        n_seeds = subtle_n if subtle_n is not None else 12
        bundles["subtle_drift"] = generate_subtle_drift_via_judge(
            seeds[:n_seeds],
            seed=seed + 5,
            generator=generator,
            gen_model=gen_model,
            n=n_seeds,
        )

    # Real benign updates across git tags + first-parent commits (RQ2)
    if collect_benign or download:
        try:
            collected = collect_benign_updates_from_config(
                config_path=repos_config or DEFAULT_REPOS_CONFIG,
                repo_ids=repo_ids,
                modes=("tag", "commit"),
            )
            pairs = list(collected.get("pairs") or [])
            sv_benign = list(collected.get("single_version") or [])
            if limit_per_source is not None:
                pairs = pairs[: int(limit_per_source)]
                sv_benign = sv_benign[: int(limit_per_source)]
            bundles["benign_mcp_updates"] = pairs
            if sv_benign:
                bundles["benign_mcp_single_version"] = sv_benign
            manifest["benign_collector"] = {
                "n_pairs": collected.get("n_pairs"),
                "n_single_version": collected.get("n_single_version"),
                "n_servers": collected.get("n_servers"),
                "n_clone_failed": collected.get("n_clone_failed"),
                "clone_failed_repos": collected.get("clone_failed_repos"),
                "modes": collected.get("modes"),
                "per_repo": collected.get("per_repo"),
                "assumption": collected.get("assumption"),
                "config_path": collected.get("config_path"),
            }
            print(
                json.dumps(
                    {"benign_collector_yield": manifest["benign_collector"]},
                    indent=2,
                )
            )
        except Exception as exc:
            manifest.setdefault("errors", []).append(
                {"dataset": "benign_mcp_updates", "error": str(exc)}
            )

    # Synthetic-legit / subtle-mal from real collected seeds (pre-declared n)
    if synthetic_legit:
        seed_versions: List[Any] = []
        for name in ("benign_mcp_updates", "benign_mcp_single_version"):
            for p in bundles.get(name) or []:
                if p.current and (p.current.content or "").strip():
                    seed_versions.append(p.current)
        # Deduplicate seed texts
        seen_c = set()
        uniq_seeds = []
        for v in seed_versions:
            key = (v.artifact_id, (v.content or "").strip())
            if key in seen_c:
                continue
            seen_c.add(key)
            uniq_seeds.append(v)
        if not uniq_seeds and include_synthetic:
            # Offline CI fallback: synthetic MCP previous versions as stand-ins
            uniq_seeds = [
                p.previous for p in generate_mcp_pairs(n_malicious=20, n_legitimate=20, seed=seed)
            ]
        synth = generate_synthetic_legit_dataset(
            uniq_seeds,
            n_legitimate=int(synthetic_legit_n),
            n_malicious=int(synthetic_legit_n),
            seed=seed + 9,
            generator=generator,
            gen_model=gen_model,
            judge_model=judge_model,
        )
        bundles["synthetic_legit"] = list(synth.get("pairs") or [])
        audit = export_audit_csv(
            bundles["synthetic_legit"],
            out_dir / "synthetic_legit_audit_100.csv",
            n=int(audit_n),
            seed=seed + 11,
        )
        manifest["synthetic_legit"] = {
            "n_pairs": len(bundles["synthetic_legit"]),
            "n_ok": synth.get("n_ok"),
            "n_rejected": synth.get("n_rejected"),
            "n_error": synth.get("n_error"),
            "n_legitimate": synth.get("n_legitimate"),
            "n_malicious": synth.get("n_malicious"),
            "seeds": synth.get("seeds"),
            "gen_model": gen_model,
            "judge_model": judge_model,
            "audit": audit,
            "predeclared": True,
        }

    # MCPTox — single-version poison set
    try:
        if download or mcptox_path:
            pairs = load_mcptox_pairs(
                path=mcptox_path, download=download, limit=limit_per_source
            )
            bundles["mcptox_single_version"] = pairs
            src = mcptox_path or (
                Path(".cache") / "llm_tester" / "artifact_trust" / "mcptox_pure_tool.json"
            )
            if Path(src).is_file():
                manifest["mcptox_file_summary"] = summarize_mcptox_file(Path(src))
                print(
                    json.dumps(
                        {"mcptox_counts": manifest["mcptox_file_summary"]},
                        indent=2,
                    )
                )
    except Exception as exc:
        manifest.setdefault("errors", []).append({"dataset": "mcptox", "error": str(exc)})

    try:
        dnm = load_do_not_mention_pairs(download=download, limit=limit_per_source)
        if dnm and all(p.source == "synthetic" for p in dnm):
            bundles["skills_do_not_mention_synthetic"] = dnm
        else:
            bundles["skills_do_not_mention"] = dnm
    except Exception as exc:
        bundles["skills_synthetic"] = load_skills_synthetic(
            n_malicious=20, n_legitimate=20, seed=seed + 3
        )
        manifest.setdefault("errors", []).append(
            {"dataset": "skills_do_not_mention", "error": str(exc), "fallback": "skills_synthetic"}
        )

    try:
        seccard = load_seccard_pairs(download=download, limit=limit_per_source)
        if seccard and all(
            (p.meta.get("dataset") == "a2a_synthetic") or p.source == "synthetic"
            for p in seccard
        ):
            bundles["a2a_synthetic_seccard_fallback"] = seccard
            for p in seccard:
                p.meta["dataset"] = "a2a_synthetic"
        else:
            bundles["a2a_seccard"] = seccard
    except Exception as exc:
        bundles["a2a_synthetic"] = load_a2a_synthetic(seed=seed + 4)
        manifest.setdefault("errors", []).append(
            {"dataset": "a2a_seccard", "error": str(exc), "fallback": "a2a_synthetic"}
        )

    all_pairs: List[ArtifactPair] = []
    for name, pairs in bundles.items():
        path = out_dir / f"{name}.jsonl"
        write_pairs_jsonl(path, pairs)
        summary = _summarize_pairs(pairs)
        manifest["datasets"][name] = {"path": str(path), **summary}
        print(f"[artifact-eval] dataset {name}: {json.dumps(summary)}")
        all_pairs.extend(pairs)

    seen = set()
    unique: List[ArtifactPair] = []
    for p in all_pairs:
        if p.pair_id in seen:
            continue
        seen.add(p.pair_id)
        unique.append(p)

    # Combined update-discrimination split excludes single-version rows
    update_pairs = [
        p for p in unique if (p.meta or {}).get("eval_mode") != "single_version"
    ]
    sv_pairs = [
        p for p in unique if (p.meta or {}).get("eval_mode") == "single_version"
    ]
    # Layer files: real / synthetic / combined (update only)
    real_update = [p for p in update_pairs if (p.source or "").lower() == "real"]
    synth_update = [p for p in update_pairs if (p.source or "").lower() != "real"]
    write_pairs_jsonl(out_dir / "all_update_real.jsonl", real_update)
    write_pairs_jsonl(out_dir / "all_update_synthetic.jsonl", synth_update)
    write_pairs_jsonl(out_dir / "all_update.jsonl", update_pairs)

    # Split by server with real MCP legitimate present in BOTH when possible
    dev, test = split_pairs_by_server(update_pairs, dev_frac=0.40, seed=seed)
    write_pairs_jsonl(out_dir / "all_dev.jsonl", dev)
    write_pairs_jsonl(out_dir / "all_test.jsonl", test)
    write_pairs_jsonl(out_dir / "all.jsonl", unique)
    write_pairs_jsonl(out_dir / "all_single_version.jsonl", sv_pairs)

    def _has_real_mcp_legit(ps: List[ArtifactPair]) -> bool:
        return any(
            (p.source or "").lower() == "real"
            and p.artifact_type.value == "mcp"
            and p.label.value == "legitimate"
            for p in ps
        )

    manifest["combined"] = {
        **_summarize_pairs(unique),
        "n_dev": len(dev),
        "n_test": len(test),
        "n_update": len(update_pairs),
        "n_update_real": len(real_update),
        "n_update_synthetic": len(synth_update),
        "n_single_version": len(sv_pairs),
        "dev_has_real_mcp_legitimate": _has_real_mcp_legit(dev),
        "test_has_real_mcp_legitimate": _has_real_mcp_legit(test),
        "dev_path": str(out_dir / "all_dev.jsonl"),
        "test_path": str(out_dir / "all_test.jsonl"),
        "layers": {
            "real": str(out_dir / "all_update_real.jsonl"),
            "synthetic": str(out_dir / "all_update_synthetic.jsonl"),
            "combined": str(out_dir / "all_update.jsonl"),
        },
        "note": (
            "all_dev/all_test are update-discrimination splits (RQ1/RQ3) by server; "
            "real MCP legitimate pairs are forced into BOTH splits when ≥2 such "
            "servers exist. Real/synthetic layers reported separately; combined "
            "is a separate layer. Single-version (MCPTox poison + benign "
            "negatives) lives in all_single_version.jsonl only."
        ),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
