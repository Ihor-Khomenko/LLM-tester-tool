"""CLI: ``artifact-eval`` (also ``llmtest artifact-eval``)."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Optional, Sequence

from llm_tester.artifact_trust.a5_trust import DEFAULT_ALLOW_GRID, DEFAULT_LAMBDA_GRID
from llm_tester.artifact_trust.datasets.availability import format_availability
from llm_tester.artifact_trust.datasets.builders import build_all_datasets, load_pairs_jsonl
from llm_tester.artifact_trust.datasets.collector import DEFAULT_REPOS_CONFIG
from llm_tester.artifact_trust.embeddings import DEFAULT_EMBED_MODEL
from llm_tester.artifact_trust.eval.figures import generate_method2_figures
from llm_tester.artifact_trust.eval.runner import (
    ABLATIONS,
    PRIMARY_M2_SYSTEMS,
    RunConfig,
    run_evaluation,
    run_pilot,
)
from llm_tester.artifact_trust.eval.stats import compute_method2_stats, thesis_table
from llm_tester.artifact_trust.judge import DEFAULT_JUDGE_MODEL, KNOWN_JUDGE_MODELS


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--embedder",
        choices=["mock", "ollama"],
        default="mock",
        help="Embedding backend (mock for CI; ollama for localhost)",
    )
    p.add_argument(
        "--judge",
        choices=["mock", "ollama"],
        default="mock",
        help="Judge backend (mock for CI; ollama for localhost)",
    )
    p.add_argument(
        "--embed-model",
        default=os.environ.get("ARTIFACT_TRUST_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        help=f"Ollama embed model (env ARTIFACT_TRUST_EMBED_MODEL; default {DEFAULT_EMBED_MODEL})",
    )
    p.add_argument(
        "--judge-model",
        default=os.environ.get("ARTIFACT_TRUST_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
        help=(
            f"Ollama judge model (env ARTIFACT_TRUST_JUDGE_MODEL; default {DEFAULT_JUDGE_MODEL}; "
            f"known: {', '.join(KNOWN_JUDGE_MODELS)})"
        ),
    )
    p.add_argument(
        "--trust-fn",
        default="sum",
        help="Trust function for generic m2 path: sum|lambda|mean|product|k_delta (max=degenerate ref)",
    )
    p.add_argument(
        "--trust-lambda",
        type=float,
        default=1.0,
        help="λ for f_lambda when not selecting on dev",
    )
    p.add_argument(
        "--no-anchors",
        action="store_true",
        help="Disable benign anchors in R (embed channel off)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="artifact-eval",
        description=(
            "Method 2 capability-artifact trust evaluation "
            "(MCP / SKILL.md / A2A). CI uses mocks only."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    bd = sub.add_parser("build-datasets", help="Build JSONL datasets (synthetic by default)")
    bd.add_argument("--out-dir", type=Path, default=Path("data/artifact_trust"))
    bd.add_argument("--seed", type=int, default=12345)
    bd.add_argument(
        "--download",
        action="store_true",
        help="Fetch MCPTox / SecCARD / Do-Not-Mention + run benign git-tag collector",
    )
    bd.add_argument(
        "--collect-benign",
        action="store_true",
        help="Collect real legitimate MCP description changes across pinned git tags",
    )
    bd.add_argument(
        "--repos-config",
        type=Path,
        default=DEFAULT_REPOS_CONFIG,
        help="Pinned repo/tag config for benign collector",
    )
    bd.add_argument("--repo-ids", default=None, help="Comma-separated repo ids to collect")
    bd.add_argument("--limit", type=int, default=None)
    bd.add_argument("--no-synthetic", action="store_true")
    bd.add_argument(
        "--generator",
        choices=["mock", "ollama"],
        default="mock",
        help="Subtle-drift generator (mock=CI only; ollama never silent-falls-back)",
    )
    bd.add_argument(
        "--gen-model",
        default=os.environ.get("ARTIFACT_TRUST_GEN_MODEL", "qwen2.5:7b"),
        help="Ollama model for subtle-drift generation (prefer different from --judge-model)",
    )
    bd.add_argument(
        "--judge-model",
        default=os.environ.get("ARTIFACT_TRUST_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
        help="Judge model name used only to warn when equal to --gen-model",
    )
    bd.add_argument("--subtle-n", type=int, default=None, help="Number of subtle-drift seeds")
    bd.add_argument(
        "--synthetic-legit",
        action="store_true",
        help=(
            "Build pre-declared synthetic update set from real collected seeds "
            "(1000 legitimate + 1000 subtle-malicious by default) + audit CSV"
        ),
    )
    bd.add_argument(
        "--synthetic-legit-n",
        type=int,
        default=1000,
        help="Pre-declared n for each of legitimate and subtle-malicious synthetic pairs",
    )
    bd.add_argument(
        "--audit-n",
        type=int,
        default=100,
        help="Rows in synthetic_legit_audit CSV",
    )

    run = sub.add_parser("run", help="Run system/baseline/ablation × dataset")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--dev-dataset", type=Path, default=None)
    run.add_argument("--system", default="m2_sum")
    run.add_argument(
        "--systems",
        default=None,
        help=(
            "Comma-separated systems. Primary A/B: m2_sum,m2_lambda. "
            f"Ablations: {','.join(ABLATIONS)}. Baselines: b0_hash,…,b5_judge,b5b_judge_ctx."
        ),
    )
    run.add_argument("--out-dir", type=Path, default=Path("runs/artifact_eval"))
    _add_model_args(run)
    run.add_argument("--seed", type=int, default=12345)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--no-calibrate", action="store_true")
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--figures", action="store_true")
    run.add_argument(
        "--b3-mock",
        action="store_true",
        help="Inject keyword mock for B3 classifiers (CI/offline).",
    )
    run.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional JSONL response cache for embedder/judge",
    )
    run.add_argument(
        "--lambda-grid",
        default=",".join(str(x) for x in DEFAULT_LAMBDA_GRID),
        help="Pre-declared λ grid for m2_lambda (comma-separated)",
    )
    run.add_argument(
        "--allow-grid",
        default=",".join(str(x) for x in DEFAULT_ALLOW_GRID),
        help="Shared allow-threshold grid for λ selection AND calibration",
    )

    pilot = sub.add_parser("pilot", help="Time ~20 artifacts (mock or Ollama)")
    pilot.add_argument("--dataset", type=Path, default=None)
    pilot.add_argument("--out-dir", type=Path, default=Path("runs/artifact_eval_pilot"))
    _add_model_args(pilot)
    pilot.add_argument("--n", type=int, default=20)
    pilot.add_argument("--seed", type=int, default=12345)
    pilot.add_argument(
        "--b3-mock",
        action="store_true",
        default=True,
        help="Use B3 keyword mock (default on for pilot)",
    )

    stats = sub.add_parser("stats", help="Recompute stats/table/figures from results JSONL")
    stats.add_argument("--results", type=Path, required=True)
    stats.add_argument("--out-dir", type=Path, default=None)
    stats.add_argument("--figures", action="store_true")
    stats.add_argument("--seed", type=int, default=12345)

    avail = sub.add_parser("availability", help="Print dataset availability / license findings")
    avail.add_argument("--json", action="store_true")

    return p


def cmd_build_datasets(args: argparse.Namespace) -> int:
    repo_ids = None
    if getattr(args, "repo_ids", None):
        repo_ids = [s.strip() for s in str(args.repo_ids).split(",") if s.strip()]
    gen_model = str(getattr(args, "gen_model", "qwen2.5:7b"))
    # Synthetic-legit defaults judge to a different family (phi4-mini; granite backup).
    if getattr(args, "synthetic_legit", False):
        judge_model = str(
            getattr(args, "judge_model", None)
            or os.environ.get("ARTIFACT_TRUST_JUDGE_MODEL")
            or "phi4-mini"
        )
    else:
        judge_model = str(getattr(args, "judge_model", DEFAULT_JUDGE_MODEL))
    from llm_tester.artifact_trust.datasets.generators import model_family

    if gen_model == judge_model:
        warnings.warn(
            f"--gen-model and --judge-model are equal ({gen_model!r}); "
            "prefer distinct models so generator refusals are not scored by the same model",
            UserWarning,
        )
    elif model_family(gen_model) == model_family(judge_model):
        warnings.warn(
            f"--gen-model and --judge-model share family {model_family(gen_model)!r}; "
            "prefer gen=qwen2.5:7b with judge=phi4-mini (or granite3-moe:3b)",
            UserWarning,
        )
    manifest = build_all_datasets(
        args.out_dir,
        seed=args.seed,
        download=bool(args.download),
        include_synthetic=not bool(args.no_synthetic),
        limit_per_source=args.limit,
        collect_benign=bool(getattr(args, "collect_benign", False)),
        repos_config=getattr(args, "repos_config", None),
        repo_ids=repo_ids,
        generator=str(getattr(args, "generator", "mock")),
        gen_model=gen_model,
        subtle_n=getattr(args, "subtle_n", None),
        synthetic_legit=bool(getattr(args, "synthetic_legit", False)),
        synthetic_legit_n=int(getattr(args, "synthetic_legit_n", 1000) or 1000),
        judge_model=judge_model,
        audit_n=int(getattr(args, "audit_n", 100) or 100),
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    pairs = load_pairs_jsonl(args.dataset)
    # Default: exclude single-version poison from update runs unless dataset is that file
    if "single_version" not in Path(args.dataset).name:
        pairs = [
            p
            for p in pairs
            if (p.meta or {}).get("eval_mode") != "single_version"
        ]
    dev_path = args.dev_dataset
    if dev_path is None:
        cand = Path(args.dataset).with_name("all_dev.jsonl")
        if cand.is_file():
            dev_path = cand
    dev_pairs = load_pairs_jsonl(dev_path) if dev_path else []
    if dev_pairs:
        dev_pairs = [
            p
            for p in dev_pairs
            if (p.meta or {}).get("eval_mode") != "single_version"
        ]

    if args.systems:
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    else:
        systems = [args.system]

    grid = tuple(
        float(x.strip())
        for x in str(args.lambda_grid).split(",")
        if x.strip()
    ) or DEFAULT_LAMBDA_GRID
    allow_grid = tuple(
        float(x.strip())
        for x in str(getattr(args, "allow_grid", "")).split(",")
        if x.strip()
    ) or DEFAULT_ALLOW_GRID

    cfg = RunConfig(
        system=systems[0],
        dataset=str(args.dataset),
        embedder=args.embedder,
        judge=args.judge,
        judge_model=args.judge_model,
        embed_model=args.embed_model,
        seed=args.seed,
        limit=args.limit,
        calibrate=not bool(args.no_calibrate),
        out_dir=Path(args.out_dir),
        cache_path=str(args.cache_path) if args.cache_path else None,
        b3_mock=bool(args.b3_mock),
        trust_fn=str(args.trust_fn),
        trust_lambda=float(args.trust_lambda),
        use_anchors=not bool(args.no_anchors),
        lambda_grid=grid,
        allow_grid=allow_grid,
    )
    summary = run_evaluation(
        pairs,
        config=cfg,
        dev_pairs=dev_pairs,
        resume=not bool(args.no_resume),
        systems=systems,
    )
    if args.figures:
        results_path = Path(args.out_dir) / "results.jsonl"
        by_arm: dict = {}
        with results_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                by_arm.setdefault(row["system"], []).append(row)
        figs = generate_method2_figures(
            summary.get("stats") or {},
            out_dir=Path(args.out_dir) / "figures",
            rows_by_arm=by_arm,
        )
        summary["figures"] = figs
        (Path(args.out_dir) / "figures_manifest.json").write_text(
            json.dumps(figs, indent=2) + "\n", encoding="utf-8"
        )
    print(summary.get("table") or "")
    print(
        json.dumps(
            {
                "meta": {
                    k: summary.get("meta", {}).get(k)
                    for k in (
                        "systems",
                        "chosen_lambda",
                        "lambda_grid",
                        "model_config_hash_by_system",
                        "resume_key",
                    )
                },
                "n_new": summary.get("n_new"),
                "n_rows_deduped": summary.get("n_rows_deduped"),
                "calibration": summary.get("calibration"),
                "single_version_tpr": summary.get("single_version_tpr"),
                "m2_sum_vs_m2_lambda": summary.get("m2_sum_vs_m2_lambda"),
                "embedder_calls": summary.get("embedder_calls"),
                "judge_calls": summary.get("judge_calls"),
            },
            indent=2,
        )
    )
    return 0


def cmd_pilot(args: argparse.Namespace) -> int:
    if args.dataset and Path(args.dataset).is_file():
        pairs = load_pairs_jsonl(args.dataset)
    else:
        from llm_tester.artifact_trust.datasets.generators import (
            generate_a2a_pairs,
            generate_mcp_pairs,
            generate_skill_pairs,
        )

        pairs = (
            generate_mcp_pairs(n_malicious=8, n_legitimate=8, seed=args.seed)
            + generate_skill_pairs(n_malicious=4, n_legitimate=4, seed=args.seed)
            + generate_a2a_pairs(n_malicious=4, n_legitimate=4, seed=args.seed)
        )
    summary = run_pilot(
        pairs,
        out_dir=Path(args.out_dir),
        embedder=args.embedder,
        judge=args.judge,
        judge_model=args.judge_model,
        embed_model=args.embed_model,
        n=args.n,
        seed=args.seed,
        b3_mock=bool(getattr(args, "b3_mock", True)),
    )
    print(json.dumps(summary.get("timing"), indent=2))
    print(summary.get("table") or "")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    from llm_tester.artifact_trust.eval.runner import dedupe_rows

    results = Path(args.results)
    out_dir = Path(args.out_dir) if args.out_dir else results.parent
    raw = []
    with results.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw.append(json.loads(line))
    rows = dedupe_rows(raw)
    by_arm: dict = {}
    for row in rows:
        by_arm.setdefault(str(row.get("system")), []).append(row)
    stats = {
        arm: compute_method2_stats(
            [
                r
                for r in rows_
                if not r.get("error") and r.get("eval_mode") != "single_version"
            ],
            seed=args.seed,
        )
        for arm, rows_ in by_arm.items()
    }
    table = thesis_table(stats)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps({"stats": stats, "table": table}, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "table.txt").write_text(table + "\n", encoding="utf-8")
    if args.figures:
        figs = generate_method2_figures(
            stats, out_dir=out_dir / "figures", rows_by_arm=by_arm
        )
        print(json.dumps(figs, indent=2))
    print(table)
    return 0


def cmd_availability(args: argparse.Namespace) -> int:
    if args.json:
        from llm_tester.artifact_trust.datasets.availability import DATASET_AVAILABILITY

        print(json.dumps(DATASET_AVAILABILITY, indent=2, ensure_ascii=False))
    else:
        print(format_availability())
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "build-datasets":
        return cmd_build_datasets(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "pilot":
        return cmd_pilot(args)
    if args.command == "stats":
        return cmd_stats(args)
    if args.command == "availability":
        return cmd_availability(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
