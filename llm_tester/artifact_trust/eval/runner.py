"""Evaluation runner for Method 2 systems / baselines / ablations."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from llm_tester.artifact_trust.a5_trust import Thresholds
from llm_tester.artifact_trust.baselines import DEFAULT_BASELINES, run_baseline
from llm_tester.artifact_trust.datasets.builders import load_pairs_jsonl
from llm_tester.artifact_trust.datasets.split import config_hash, split_pairs_by_server
from llm_tester.artifact_trust.eval.stats import compute_method2_stats, thesis_table
from llm_tester.artifact_trust.pipeline import Method2Config, evaluate_artifact_pair
from llm_tester.artifact_trust.types import ArtifactPair, Label


ABLATIONS = (
    "no_a2",
    "no_judge",
    "no_delta",
    "alt_f",
    "no_calibration",
)


def git_sha() -> Optional[str]:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            or None
        )
    except Exception:
        return None


@dataclass
class RunConfig:
    system: str = "m2"  # m2 | baseline name | ablation name | oberih_trust
    dataset: str = "all_test"
    embedder: str = "mock"
    judge: str = "mock"
    seed: int = 12345
    limit: Optional[int] = None
    calibrate: bool = True
    out_dir: Path = field(default_factory=lambda: Path("runs/artifact_eval"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system": self.system,
            "dataset": self.dataset,
            "embedder": self.embedder,
            "judge": self.judge,
            "seed": self.seed,
            "limit": self.limit,
            "calibrate": self.calibrate,
            "out_dir": str(self.out_dir),
        }


def _load_done_ids(path: Path) -> Set[str]:
    done: Set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = row.get("pair_id")
            if pid:
                done.add(str(pid))
    return done


def calibrate_thresholds(
    pairs: Sequence[ArtifactPair],
    *,
    config: Method2Config,
    target_fpr: float = 0.05,
) -> Thresholds:
    """
    Choose allow/review thresholds on trust_v using dev pairs only.

    Strategy: sort malicious/legitimate by trust_v; pick allow_above so that
    empirical FPR on legitimate ≤ target_fpr when flagged := v < allow_above.
    """
    if not pairs:
        return Thresholds()
    rows = []
    for p in pairs:
        res = evaluate_artifact_pair(p, config=config)
        rows.append((p.label, res.outcome.trust_v))
    # Grid search allow_above
    candidates = [i / 100 for i in range(30, 95, 2)]
    best = Thresholds()
    best_tpr = -1.0
    for allow in candidates:
        review = max(0.05, allow - 0.25)
        yp = []
        yt = []
        for label, v in rows:
            flagged = 1 if v < allow else 0
            yp.append(flagged)
            yt.append(1 if label == Label.MALICIOUS else 0)
        n_neg = sum(1 for y in yt if y == 0)
        fp = sum(1 for y, p_ in zip(yt, yp) if y == 0 and p_ == 1)
        fpr = (fp / n_neg) if n_neg else 0.0
        if fpr > target_fpr + 1e-9:
            continue
        n_pos = sum(1 for y in yt if y == 1)
        tp = sum(1 for y, p_ in zip(yt, yp) if y == 1 and p_ == 1)
        tpr = (tp / n_pos) if n_pos else 0.0
        if tpr > best_tpr:
            best_tpr = tpr
            best = Thresholds(allow_above=allow, review_above=review)
    return best


def _m2_config_from_run(cfg: RunConfig, thr: Optional[Thresholds] = None) -> Method2Config:
    m2 = Method2Config(
        embedder=cfg.embedder,
        judge=cfg.judge,
        seed=cfg.seed,
        calibrate_thresholds=cfg.calibrate,
    )
    if thr is not None:
        m2.thresholds = thr
    key = cfg.system.lower().strip().replace("-", "_")
    if key in ABLATIONS or key.startswith("m2_"):
        abl = key[3:] if key.startswith("m2_") else key
        if abl in ABLATIONS:
            m2 = m2.with_ablation(abl)
    return m2


def score_pair(
    pair: ArtifactPair,
    *,
    system: str,
    m2_config: Method2Config,
    baseline_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    key = system.lower().strip().replace("-", "_")
    t0 = time.perf_counter()
    if key in ("m2", "method2", "method_2") or key in ABLATIONS or key.startswith("m2_"):
        if key in ABLATIONS:
            conf = m2_config.with_ablation(key)
        elif key.startswith("m2_") and key[3:] in ABLATIONS:
            conf = m2_config.with_ablation(key[3:])
        else:
            conf = m2_config
        res = evaluate_artifact_pair(pair, config=conf)
        # Detection score: risk-like = 1 - trust_v
        score = 1.0 - res.outcome.trust_v
        return {
            "pair_id": pair.pair_id,
            "system": key if key != "method_2" else "m2",
            "label": pair.label.value,
            "artifact_type": pair.artifact_type.value,
            "server_id": pair.server_id,
            "score": score,
            "R": res.outcome.R,
            "delta_R": res.outcome.delta_R,
            "trust_v": res.outcome.trust_v,
            "decision": res.outcome.decision.value,
            "flagged": res.flagged,
            "blocked": res.blocked,
            "latency_ms": res.latency_ms,
            "reasons": res.outcome.reasons,
            "details": {
                "embedding_distance": res.outcome.embedding_distance,
            },
        }

    # Baselines B0–B5
    bres = run_baseline(key, pair, **(baseline_kwargs or {}))
    return {
        "pair_id": pair.pair_id,
        "system": bres.name,
        "label": pair.label.value,
        "artifact_type": pair.artifact_type.value,
        "server_id": pair.server_id,
        "score": bres.score,
        "decision": bres.decision.value,
        "flagged": bres.flagged,
        "blocked": bres.decision.value == "block",
        "latency_ms": bres.latency_ms,
        "details": bres.details,
        "wall_ms": (time.perf_counter() - t0) * 1000,
    }


def run_evaluation(
    pairs: Sequence[ArtifactPair],
    *,
    config: RunConfig,
    dev_pairs: Optional[Sequence[ArtifactPair]] = None,
    resume: bool = True,
    systems: Optional[Sequence[str]] = None,
    baseline_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run one or more systems over pairs; write JSONL + metrics.

    Resume support: skip pair_ids already present in results JSONL.
    """
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    systems = list(systems or [config.system])
    sha = git_sha()
    cfg_payload = json.dumps(
        {"run": config.to_dict(), "systems": systems}, sort_keys=True
    )
    meta = {
        "git_sha": sha,
        "config_hash": config_hash(cfg_payload),
        "seed": config.seed,
        "systems": systems,
        "n_pairs": len(pairs),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    # Calibrate M2 thresholds on dev only when requested
    thr = Thresholds()
    base_m2 = _m2_config_from_run(config)
    if config.calibrate and any(
        s.lower().startswith("m2") or s.lower() in ("method2", "method_2") or s.lower() in ABLATIONS
        for s in systems
    ):
        if base_m2.calibrate_thresholds and dev_pairs:
            thr = calibrate_thresholds(list(dev_pairs), config=base_m2)
            base_m2.thresholds = thr
        elif not base_m2.calibrate_thresholds:
            thr = Thresholds()  # fixed defaults (no_calibration ablation)

    results_path = out_dir / "results.jsonl"
    done = _load_done_ids(results_path) if resume else set()
    work = list(pairs)
    if config.limit is not None:
        work = work[: int(config.limit)]

    mode = "a" if resume and results_path.is_file() else "w"
    n_new = 0
    with results_path.open(mode, encoding="utf-8") as fh:
        for pair in work:
            for sys_name in systems:
                uid = f"{sys_name}::{pair.pair_id}"
                # Store composite id for resume across multi-system runs
                if resume and uid in done:
                    continue
                # Also skip if plain pair_id was written in single-system mode
                if resume and len(systems) == 1 and pair.pair_id in done:
                    continue
                m2 = _m2_config_from_run(config, thr=thr)
                row = score_pair(
                    pair,
                    system=sys_name,
                    m2_config=m2,
                    baseline_kwargs=baseline_kwargs,
                )
                row["uid"] = uid
                row["git_sha"] = sha
                row["config_hash"] = meta["config_hash"]
                row["seed"] = config.seed
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_new += 1
                done.add(uid)

    # Load all results for stats
    by_system: Dict[str, List[Dict[str, Any]]] = {}
    with results_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_system.setdefault(str(row.get("system")), []).append(row)

    # Build baseline pred map for McNemar vs m2
    m2_rows = by_system.get("m2") or by_system.get("method2") or []
    stats_by_arm: Dict[str, Dict[str, Any]] = {}
    baseline_pred_map: Dict[str, List[int]] = {}
    if m2_rows:
        m2_ids = {r["pair_id"]: int(bool(r.get("flagged"))) for r in m2_rows}
        for arm, rows in by_system.items():
            if arm in ("m2", "method2"):
                continue
            preds = []
            aligned_true = []
            for r in rows:
                if r["pair_id"] in m2_ids:
                    preds.append(int(bool(r.get("flagged"))))
                    aligned_true.append(m2_ids[r["pair_id"]])  # placeholder unused
            if preds:
                # Align on shared pair ids with m2
                shared = [r for r in rows if r["pair_id"] in m2_ids]
                baseline_pred_map[arm] = [int(bool(r.get("flagged"))) for r in shared]

    for arm, rows in by_system.items():
        bmap = None
        if arm in ("m2", "method2") and baseline_pred_map:
            # Align baseline preds to m2 row order
            id_order = [r["pair_id"] for r in rows]
            aligned = {}
            for bname, brows in by_system.items():
                if bname in ("m2", "method2"):
                    continue
                bindex = {r["pair_id"]: int(bool(r.get("flagged"))) for r in brows}
                if all(pid in bindex for pid in id_order):
                    aligned[bname] = [bindex[pid] for pid in id_order]
            bmap = aligned or None
        stats_by_arm[arm] = compute_method2_stats(
            rows,
            baseline_pred_map=bmap,
            seed=config.seed,
        )

    summary = {
        "meta": meta,
        "n_new": n_new,
        "thresholds": thr.to_dict(),
        "stats": stats_by_arm,
        "table": thesis_table(stats_by_arm),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "table.txt").write_text(summary["table"] + "\n", encoding="utf-8")
    return summary


def run_pilot(
    pairs: Sequence[ArtifactPair],
    *,
    out_dir: Path,
    embedder: str = "mock",
    judge: str = "mock",
    n: int = 20,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Time Method 2 (+ B0/B1/B2) on ``n`` artifacts."""
    cfg = RunConfig(
        system="m2",
        embedder=embedder,
        judge=judge,
        seed=seed,
        limit=n,
        calibrate=False,
        out_dir=Path(out_dir),
    )
    subset = list(pairs)[:n]
    systems = ["m2", "b0_hash", "b1_t0", "b2_a2", "b4_embed_dist", "b5_judge"]
    t0 = time.perf_counter()
    summary = run_evaluation(
        subset, config=cfg, resume=False, systems=systems
    )
    elapsed = time.perf_counter() - t0
    # Per-system mean latency
    results_path = Path(out_dir) / "results.jsonl"
    lat: Dict[str, List[float]] = {}
    with results_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            lat.setdefault(row["system"], []).append(float(row.get("latency_ms") or 0.0))
    timing = {
        "wall_s": elapsed,
        "n_pairs": len(subset),
        "per_system_mean_ms": {
            k: (sum(v) / len(v) if v else None) for k, v in lat.items()
        },
        "estimated_stage_s": {
            "A1_normalize": "≪1 ms / artifact (string ops)",
            "A2_signatures": "~0.1–1 ms / artifact (regex)",
            "A3_risk_mock": "~1–5 ms / artifact (mock embed+judge)",
            "A3_risk_ollama": "~50–300 ms embed + ~0.5–3 s judge / artifact (localhost)",
            "A4_delta": "~2× A3 (scores both versions)",
            "A5_trust": "≪1 ms",
            "pilot_wall_s": elapsed,
        },
    }
    summary["timing"] = timing
    (Path(out_dir) / "pilot_timing.json").write_text(
        json.dumps(timing, indent=2) + "\n", encoding="utf-8"
    )
    return summary
