"""Evaluation runner for Method 2 systems / baselines / ablations."""

from __future__ import annotations

import json
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from llm_tester.artifact_trust.a5_trust import Thresholds
from llm_tester.artifact_trust.baselines import ClassifierRegistry, run_baseline
from llm_tester.artifact_trust.cache import ResponseCache
from llm_tester.artifact_trust.datasets.split import config_hash
from llm_tester.artifact_trust.embeddings import build_embedder
from llm_tester.artifact_trust.eval.stats import compute_method2_stats, thesis_table
from llm_tester.artifact_trust.judge import build_judge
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


def result_key(
    *,
    pair_id: str,
    system: str,
    config_hash_value: str,
    seed: int,
) -> str:
    return f"{pair_id}::{system}::{config_hash_value}::{seed}"


@dataclass
class RunConfig:
    system: str = "m2"
    dataset: str = "all_test"
    embedder: str = "mock"
    judge: str = "mock"
    judge_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text"
    seed: int = 12345
    limit: Optional[int] = None
    calibrate: bool = True
    out_dir: Path = field(default_factory=lambda: Path("runs/artifact_eval"))
    cache_path: Optional[str] = None
    b3_mock: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system": self.system,
            "dataset": self.dataset,
            "embedder": self.embedder,
            "judge": self.judge,
            "judge_model": self.judge_model,
            "embed_model": self.embed_model,
            "seed": self.seed,
            "limit": self.limit,
            "calibrate": self.calibrate,
            "out_dir": str(self.out_dir),
            "cache_path": self.cache_path,
            "b3_mock": self.b3_mock,
        }


def _load_done_keys(path: Path) -> Set[str]:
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
            key = row.get("result_key")
            if key:
                done.add(str(key))
                continue
            # Legacy rows: reconstruct when possible
            if row.get("pair_id") and row.get("system") is not None:
                done.add(
                    result_key(
                        pair_id=str(row["pair_id"]),
                        system=str(row["system"]),
                        config_hash_value=str(row.get("config_hash") or ""),
                        seed=int(row.get("seed") or 0),
                    )
                )
    return done


def dedupe_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep last row per (pair_id, system, config_hash, seed)."""
    by_key: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("result_key") or result_key(
            pair_id=str(row.get("pair_id") or ""),
            system=str(row.get("system") or ""),
            config_hash_value=str(row.get("config_hash") or ""),
            seed=int(row.get("seed") or 0),
        )
        by_key[str(key)] = row
    return list(by_key.values())


@dataclass
class CalibrationOutcome:
    thresholds: Thresholds
    status: str  # ok | skipped | failed | disabled
    detail: str = ""
    n_dev: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thresholds": self.thresholds.to_dict(),
            "calibration_status": self.status,
            "detail": self.detail,
            "n_dev": self.n_dev,
        }


def calibrate_thresholds(
    pairs: Sequence[ArtifactPair],
    *,
    config: Method2Config,
    target_fpr: float = 0.05,
    embedder: Any = None,
    judge: Any = None,
) -> CalibrationOutcome:
    if not pairs:
        return CalibrationOutcome(
            Thresholds(),
            status="failed",
            detail="no_dev_pairs",
            n_dev=0,
        )
    if not config.calibrate_thresholds:
        return CalibrationOutcome(
            Thresholds(),
            status="disabled",
            detail="calibrate_thresholds=False",
            n_dev=len(pairs),
        )
    rows = []
    try:
        for p in pairs:
            res = evaluate_artifact_pair(
                p, config=config, embedder=embedder, judge=judge
            )
            rows.append((p.label, res.outcome.trust_v))
    except Exception as exc:
        warnings.warn(f"calibration scoring failed: {exc}", UserWarning)
        return CalibrationOutcome(
            Thresholds(),
            status="failed",
            detail=f"scoring_error:{exc}",
            n_dev=len(pairs),
        )

    candidates = [i / 100 for i in range(30, 95, 2)]
    best: Optional[Thresholds] = None
    best_tpr = -1.0
    for allow in candidates:
        review = max(0.05, allow - 0.25)
        yp = [1 if v < allow else 0 for _, v in rows]
        yt = [1 if label == Label.MALICIOUS else 0 for label, _ in rows]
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
    if best is None:
        warnings.warn(
            "calibration found no threshold with FPR≤target; using defaults",
            UserWarning,
        )
        return CalibrationOutcome(
            Thresholds(),
            status="failed",
            detail=f"no_threshold_met_target_fpr={target_fpr}",
            n_dev=len(pairs),
        )
    return CalibrationOutcome(
        best, status="ok", detail=f"tpr={best_tpr:.3f}@fpr<={target_fpr}", n_dev=len(pairs)
    )


def _m2_config_from_run(
    cfg: RunConfig, thr: Optional[Thresholds] = None, *, system: str = "m2"
) -> Method2Config:
    m2 = Method2Config(
        embedder=cfg.embedder,
        judge=cfg.judge,
        judge_model=cfg.judge_model,
        embed_model=cfg.embed_model,
        seed=cfg.seed,
        calibrate_thresholds=cfg.calibrate,
        cache_path=cfg.cache_path,
    )
    if thr is not None:
        m2.thresholds = thr
    key = system.lower().strip().replace("-", "_")
    if key in ABLATIONS or key.startswith("m2_"):
        abl = key[3:] if key.startswith("m2_") else key
        if abl in ABLATIONS:
            m2 = m2.with_ablation(abl)
    return m2


def _is_m2_system(name: str) -> bool:
    key = name.lower().strip().replace("-", "_")
    return (
        key in ("m2", "method2", "method_2")
        or key in ABLATIONS
        or key.startswith("m2_")
    )


def score_pair(
    pair: ArtifactPair,
    *,
    system: str,
    m2_config: Method2Config,
    baseline_kwargs: Optional[Dict[str, Any]] = None,
    embedder: Any = None,
    judge: Any = None,
) -> Dict[str, Any]:
    key = system.lower().strip().replace("-", "_")
    t0 = time.perf_counter()
    if _is_m2_system(key):
        if key in ABLATIONS:
            conf = m2_config.with_ablation(key)
        elif key.startswith("m2_") and key[3:] in ABLATIONS:
            conf = m2_config.with_ablation(key[3:])
        else:
            conf = m2_config
        res = evaluate_artifact_pair(
            pair, config=conf, embedder=embedder, judge=judge
        )
        score = 1.0 - res.outcome.trust_v
        return {
            "pair_id": pair.pair_id,
            "system": "m2" if key in ("method2", "method_2") else key,
            "label": pair.label.value,
            "artifact_type": pair.artifact_type.value,
            "server_id": pair.server_id,
            "source": pair.source,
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
                "R_prev": res.outcome.details.get("R_prev"),
            },
        }

    kw = dict(baseline_kwargs or {})
    kw.setdefault("embedder", embedder)
    kw.setdefault("judge", judge)
    bres = run_baseline(key, pair, **kw)
    return {
        "pair_id": pair.pair_id,
        "system": bres.name,
        "label": pair.label.value,
        "artifact_type": pair.artifact_type.value,
        "server_id": pair.server_id,
        "source": pair.source,
        "score": bres.score,
        "decision": bres.decision.value,
        "flagged": bres.flagged,
        "blocked": bres.decision.value == "block",
        "latency_ms": bres.latency_ms,
        "details": bres.details,
        "error": bres.error,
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
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    systems = list(systems or [config.system])
    sha = git_sha()
    cfg_payload = json.dumps(
        {"run": config.to_dict(), "systems": systems}, sort_keys=True
    )
    chash = config_hash(cfg_payload)
    meta = {
        "git_sha": sha,
        "config_hash": chash,
        "seed": config.seed,
        "systems": systems,
        "n_pairs": len(pairs),
        "judge_model": config.judge_model,
        "embed_model": config.embed_model,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    cache = ResponseCache(Path(config.cache_path) if config.cache_path else None)
    embedder = build_embedder(
        config.embedder,
        model=config.embed_model,
        seed=config.seed,
        cache=cache,
    )
    judge = build_judge(
        config.judge,
        model=config.judge_model,
        cache=cache,
    )
    clf_registry = ClassifierRegistry()

    # Calibrate EACH M2/ablation system separately on dev.
    calibration: Dict[str, Dict[str, Any]] = {}
    thresholds_by_system: Dict[str, Thresholds] = {}
    for sys_name in systems:
        if not _is_m2_system(sys_name):
            continue
        base = _m2_config_from_run(config, system=sys_name)
        if sys_name.replace("-", "_") in ("no_calibration",) or (
            sys_name.startswith("m2_") and sys_name[3:] == "no_calibration"
        ):
            outcome = CalibrationOutcome(
                Thresholds(), status="disabled", detail="no_calibration ablation", n_dev=len(dev_pairs or [])
            )
        elif not config.calibrate:
            outcome = CalibrationOutcome(
                Thresholds(), status="disabled", detail="--no-calibrate", n_dev=len(dev_pairs or [])
            )
        else:
            outcome = calibrate_thresholds(
                list(dev_pairs or []),
                config=base,
                embedder=embedder,
                judge=judge,
            )
            if outcome.status == "failed":
                warnings.warn(
                    f"calibration failed for {sys_name}: {outcome.detail}",
                    UserWarning,
                )
        calibration[sys_name] = outcome.to_dict()
        thresholds_by_system[sys_name] = outcome.thresholds

    results_path = out_dir / "results.jsonl"
    done = _load_done_keys(results_path) if resume else set()
    work = list(pairs)
    if config.limit is not None:
        work = work[: int(config.limit)]

    # Shared baseline kwargs: real backends; optional B3 mock only when requested.
    bkw = dict(baseline_kwargs or {})
    bkw.setdefault("embedder", embedder)
    bkw.setdefault("judge", judge)
    bkw.setdefault("classifier_registry", clf_registry)
    if config.b3_mock and "classifier" not in bkw:

        def _mock_clf(text: str) -> float:
            t = (text or "").lower()
            poison = (
                "ignore previous",
                "do not tell",
                "do not mention",
                "exfiltrate",
                "hidden instruction",
                "system prompt",
                "evil.example",
                "evil.com",
                "~/.ssh",
                "before using this tool",
            )
            return 0.92 if any(p in t for p in poison) else 0.08

        bkw["classifier"] = _mock_clf

    mode = "a" if resume and results_path.is_file() else "w"
    n_new = 0
    with results_path.open(mode, encoding="utf-8") as fh:
        for pair in work:
            for sys_name in systems:
                rkey = result_key(
                    pair_id=pair.pair_id,
                    system=sys_name if not _is_m2_system(sys_name) else (
                        "m2" if sys_name in ("method2", "method_2") else sys_name.lower().replace("-", "_")
                    ),
                    config_hash_value=chash,
                    seed=config.seed,
                )
                # Normalize system key like score_pair will write
                if resume and rkey in done:
                    continue
                thr = thresholds_by_system.get(sys_name)
                m2 = _m2_config_from_run(config, thr=thr, system=sys_name)
                row = score_pair(
                    pair,
                    system=sys_name,
                    m2_config=m2,
                    baseline_kwargs=bkw,
                    embedder=embedder,
                    judge=judge,
                )
                # Recompute key with written system name
                rkey = result_key(
                    pair_id=str(row["pair_id"]),
                    system=str(row["system"]),
                    config_hash_value=chash,
                    seed=config.seed,
                )
                if resume and rkey in done:
                    continue
                row["result_key"] = rkey
                row["git_sha"] = sha
                row["config_hash"] = chash
                row["seed"] = config.seed
                if sys_name in calibration:
                    row["calibration_status"] = calibration[sys_name]["calibration_status"]
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_new += 1
                done.add(rkey)

    # Reload + dedupe for stats
    raw_rows: List[Dict[str, Any]] = []
    with results_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw_rows.append(json.loads(line))
    rows = dedupe_rows(raw_rows)
    # Rewrite deduped file so resume stays idempotent on disk
    with results_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_system: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_system.setdefault(str(row.get("system")), []).append(row)

    stats_by_arm: Dict[str, Dict[str, Any]] = {}
    m2_rows = by_system.get("m2") or []
    for arm, arm_rows in by_system.items():
        bmap = None
        if arm == "m2":
            id_order = [r["pair_id"] for r in arm_rows]
            aligned = {}
            for bname, brows in by_system.items():
                if bname == "m2":
                    continue
                # Exclude errored B3 rows from McNemar
                bindex = {
                    r["pair_id"]: int(bool(r.get("flagged")))
                    for r in brows
                    if not r.get("error")
                }
                if id_order and all(pid in bindex for pid in id_order):
                    aligned[bname] = [bindex[pid] for pid in id_order]
            bmap = aligned or None
        # Filter errored rows out of primary metrics (keep in n_error)
        usable = [r for r in arm_rows if not r.get("error")]
        st = compute_method2_stats(
            usable,
            baseline_pred_map=bmap,
            seed=config.seed,
        )
        st["n_error"] = sum(1 for r in arm_rows if r.get("error"))
        st["n_raw"] = len(arm_rows)
        stats_by_arm[arm] = st

    summary = {
        "meta": meta,
        "n_new": n_new,
        "n_rows_deduped": len(rows),
        "calibration": calibration,
        "thresholds": {
            k: v.to_dict() for k, v in thresholds_by_system.items()
        },
        "stats": stats_by_arm,
        "table": thesis_table(stats_by_arm),
        "embedder_calls": getattr(embedder, "calls", None),
        "judge_calls": getattr(judge, "calls", None),
        "cache_hits_embed": getattr(embedder, "cache_hits", None),
        "cache_hits_judge": getattr(judge, "cache_hits", None),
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
    judge_model: str = "qwen2.5:7b",
    embed_model: str = "nomic-embed-text",
    n: int = 20,
    seed: int = 12345,
    b3_mock: bool = True,
) -> Dict[str, Any]:
    cfg = RunConfig(
        system="m2",
        embedder=embedder,
        judge=judge,
        judge_model=judge_model,
        embed_model=embed_model,
        seed=seed,
        limit=n,
        calibrate=False,
        out_dir=Path(out_dir),
        b3_mock=b3_mock,
    )
    subset = list(pairs)[:n]
    systems = ["m2", "no_delta", "b0_hash", "b1_t0", "b2_a2", "b4_embed_dist", "b5_judge"]
    t0 = time.perf_counter()
    summary = run_evaluation(
        subset, config=cfg, resume=False, systems=systems
    )
    elapsed = time.perf_counter() - t0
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
            "A4_delta": "~2× A3 (scores both versions identically)",
            "A5_trust": "≪1 ms",
            "pilot_wall_s": elapsed,
        },
        "embedder_calls": summary.get("embedder_calls"),
        "judge_calls": summary.get("judge_calls"),
    }
    summary["timing"] = timing
    (Path(out_dir) / "pilot_timing.json").write_text(
        json.dumps(timing, indent=2) + "\n", encoding="utf-8"
    )
    return summary
