"""CLI: ``artifact-eval`` (also ``llmtest artifact-eval``)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Sequence

from llm_tester.artifact_trust.baselines import DEFAULT_BASELINES
from llm_tester.artifact_trust.datasets.availability import format_availability
from llm_tester.artifact_trust.datasets.builders import build_all_datasets, load_pairs_jsonl
from llm_tester.artifact_trust.embeddings import DEFAULT_EMBED_MODEL
from llm_tester.artifact_trust.eval.figures import generate_method2_figures
from llm_tester.artifact_trust.eval.runner import ABLATIONS, RunConfig, run_evaluation, run_pilot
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
        help="Fetch MCPTox / SecCARD / Do-Not-Mention at runtime (not for CI)",
    )
    bd.add_argument("--limit", type=int, default=None)
    bd.add_argument("--no-synthetic", action="store_true")

    run = sub.add_parser("run", help="Run system/baseline/ablation × dataset")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--dev-dataset", type=Path, default=None)
    run.add_argument("--system", default="m2")
    run.add_argument("--systems", default=None)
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
        help="Inject keyword mock for B3 classifiers (CI/offline). Without this, "
        "B3 loads HF models once and records error if unavailable (never counted as allow).",
    )
    run.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional JSONL response cache for embedder/judge",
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
    manifest = build_all_datasets(
        args.out_dir,
        seed=args.seed,
        download=bool(args.download),
        include_synthetic=not bool(args.no_synthetic),
        limit_per_source=args.limit,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    pairs = load_pairs_jsonl(args.dataset)
    dev_path = args.dev_dataset
    if dev_path is None:
        cand = Path(args.dataset).with_name("all_dev.jsonl")
        if cand.is_file():
            dev_path = cand
    dev_pairs = load_pairs_jsonl(dev_path) if dev_path else []

    if args.systems:
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    else:
        systems = [args.system]

    # Auto-enable B3 mock in offline CI when HF offline and user did not ask otherwise
    b3_mock = bool(args.b3_mock)
    if not b3_mock and os.environ.get("HF_HUB_OFFLINE") == "1":
        # Still do not inject silently — leave B3 to error unless --b3-mock
        pass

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
        b3_mock=b3_mock,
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
                "meta": summary.get("meta"),
                "n_new": summary.get("n_new"),
                "n_rows_deduped": summary.get("n_rows_deduped"),
                "calibration": summary.get("calibration"),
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
        arm: compute_method2_stats([r for r in rows_ if not r.get("error")], seed=args.seed)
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
