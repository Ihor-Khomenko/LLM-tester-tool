"""Evaluation runner for Method 2 systems / baselines / ablations."""

from __future__ import annotations

import json
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from llm_tester.artifact_trust.a5_trust import (
    DEFAULT_ALLOW_GRID,
    DEFAULT_LAMBDA_GRID,
    Thresholds,
    calibrate_allow_on_dev,
    joint_select_lambda_and_threshold,
)
from llm_tester.artifact_trust.baselines import ClassifierRegistry, run_baseline
from llm_tester.artifact_trust.cache import ResponseCache
from llm_tester.artifact_trust.datasets.split import config_hash
from llm_tester.artifact_trust.embeddings import build_embedder
from llm_tester.artifact_trust.eval.stats import (
    HOLM_FAMILY_DOC,
    build_holm_family,
    compute_method2_stats,
    group_rows_by_run_key,
    paired_system_comparison,
    thesis_table,
)
from llm_tester.artifact_trust.judge import build_judge
from llm_tester.artifact_trust.pipeline import Method2Config, evaluate_artifact_pair
from llm_tester.artifact_trust.types import ArtifactPair, Label

ABLATIONS = (
    "no_a2",
    "no_judge",
    "no_delta",
    "no_anchors",
    "alt_f",
    "no_calibration",
)

# First-class trust-function systems (owner A/B).
PRIMARY_M2_SYSTEMS = ("m2_sum", "m2_lambda")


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


def model_config_payload(
    *,
    embedder: str,
    judge: str,
    judge_model: str,
    embed_model: str,
    trust_fn: str = "sum",
    trust_lambda: float = 1.0,
    trust_k: float = 1.0,
    use_anchors: bool = True,
    b3_mock: bool = False,
    calibrate: bool = True,
) -> Dict[str, Any]:
    """
    Scoring-relevant config only.

    Intentionally excludes ``systems``, ``limit``, ``out_dir``, and dataset
    paths so resume keys stay stable across limited→full / system-set changes.
    """
    return {
        "embedder": embedder,
        "judge": judge,
        "judge_model": judge_model,
        "embed_model": embed_model,
        "trust_fn": trust_fn,
        "trust_lambda": trust_lambda,
        "trust_k": trust_k,
        "use_anchors": use_anchors,
        "b3_mock": b3_mock,
        "calibrate": calibrate,
    }


def model_config_hash_value(payload: Dict[str, Any]) -> str:
    return config_hash(json.dumps(payload, sort_keys=True))


def result_key(
    *,
    pair_id: str,
    system: str,
    seed: int,
    model_config_hash: str,
) -> str:
    """Resume / dedupe key: (pair_id, system, seed, model config)."""
    return f"{pair_id}::{system}::{seed}::{model_config_hash}"


@dataclass
class RunConfig:
    system: str = "m2_sum"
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
    trust_fn: str = "sum"
    trust_lambda: float = 1.0
    trust_k: float = 1.0
    use_anchors: bool = True
    lambda_grid: Tuple[float, ...] = DEFAULT_LAMBDA_GRID
    allow_grid: Tuple[float, ...] = DEFAULT_ALLOW_GRID
    benign_anchors: Optional[List[str]] = None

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
            "trust_fn": self.trust_fn,
            "trust_lambda": self.trust_lambda,
            "trust_k": self.trust_k,
            "use_anchors": self.use_anchors,
            "lambda_grid": list(self.lambda_grid),
            "allow_grid": list(self.allow_grid),
        }

    def model_payload(self, *, trust_fn: Optional[str] = None, trust_lambda: Optional[float] = None) -> Dict[str, Any]:
        return model_config_payload(
            embedder=self.embedder,
            judge=self.judge,
            judge_model=self.judge_model,
            embed_model=self.embed_model,
            trust_fn=trust_fn if trust_fn is not None else self.trust_fn,
            trust_lambda=trust_lambda if trust_lambda is not None else self.trust_lambda,
            trust_k=self.trust_k,
            use_anchors=self.use_anchors,
            b3_mock=self.b3_mock,
            calibrate=self.calibrate,
        )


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
            if row.get("pair_id") and row.get("system") is not None:
                done.add(
                    result_key(
                        pair_id=str(row["pair_id"]),
                        system=str(row["system"]),
                        seed=int(row.get("seed") or 0),
                        model_config_hash=str(
                            row.get("model_config_hash") or row.get("config_hash") or ""
                        ),
                    )
                )
    return done


def dedupe_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep last row per (pair_id, system, seed, model_config_hash)."""
    by_key: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("result_key") or result_key(
            pair_id=str(row.get("pair_id") or ""),
            system=str(row.get("system") or ""),
            seed=int(row.get("seed") or 0),
            model_config_hash=str(
                row.get("model_config_hash") or row.get("config_hash") or ""
            ),
        )
        by_key[str(key)] = row
    return list(by_key.values())


@dataclass
class CalibrationOutcome:
    thresholds: Thresholds
    status: str  # ok | skipped | failed | disabled
    detail: str = ""
    n_dev: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "thresholds": self.thresholds.to_dict(),
            "calibration_status": self.status,
            "detail": self.detail,
            "n_dev": self.n_dev,
        }
        if self.extra:
            d.update(self.extra)
        return d


def calibrate_thresholds(
    pairs: Sequence[ArtifactPair],
    *,
    config: Method2Config,
    target_fpr: float = 0.05,
    embedder: Any = None,
    judge: Any = None,
) -> CalibrationOutcome:
    # Exclude single-version / skip_metrics pairs from update calibration
    pairs = [
        p
        for p in pairs
        if (p.meta or {}).get("eval_mode") != "single_version"
        and not (p.meta or {}).get("skip_metrics")
    ]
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
            rows.append((p.label, res.outcome.trust_v, res.outcome.R, res.outcome.delta_R))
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
        yp = [1 if v < allow else 0 for _, v, _, _ in rows]
        yt = [1 if label == Label.MALICIOUS else 0 for label, _, _, _ in rows]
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


def _normalize_system_name(name: str) -> str:
    key = name.lower().strip().replace("-", "_")
    if key in ("m2", "method2", "method_2"):
        # Default alias → m2_sum (owner A/B primary)
        return "m2_sum"
    return key


def _is_m2_system(name: str) -> bool:
    key = _normalize_system_name(name)
    return (
        key in ("m2_sum", "m2_lambda")
        or key in ABLATIONS
        or key.startswith("m2_")
    )


def _m2_config_from_run(
    cfg: RunConfig,
    thr: Optional[Thresholds] = None,
    *,
    system: str = "m2_sum",
    trust_lambda: Optional[float] = None,
) -> Method2Config:
    key = _normalize_system_name(system)
    m2 = Method2Config(
        embedder=cfg.embedder,
        judge=cfg.judge,
        judge_model=cfg.judge_model,
        embed_model=cfg.embed_model,
        seed=cfg.seed,
        calibrate_thresholds=cfg.calibrate,
        cache_path=cfg.cache_path,
        trust_fn=cfg.trust_fn,
        trust_lambda=float(
            trust_lambda if trust_lambda is not None else cfg.trust_lambda
        ),
        trust_k=cfg.trust_k,
        use_anchors=cfg.use_anchors,
        benign_anchors=list(cfg.benign_anchors) if cfg.benign_anchors else None,
    )
    if thr is not None:
        m2.thresholds = thr
    if key == "m2_sum":
        m2.trust_fn = "sum"
    elif key == "m2_lambda":
        m2.trust_fn = "lambda"
    elif key in ABLATIONS:
        m2 = m2.with_ablation(key)
    elif key.startswith("m2_") and key[3:] in ABLATIONS:
        m2 = m2.with_ablation(key[3:])
    return m2


def score_pair(
    pair: ArtifactPair,
    *,
    system: str,
    m2_config: Method2Config,
    baseline_kwargs: Optional[Dict[str, Any]] = None,
    embedder: Any = None,
    judge: Any = None,
) -> Dict[str, Any]:
    key = _normalize_system_name(system)
    t0 = time.perf_counter()
    eval_mode = str((pair.meta or {}).get("eval_mode") or "update")
    if _is_m2_system(key):
        conf = m2_config
        res = evaluate_artifact_pair(
            pair, config=conf, embedder=embedder, judge=judge
        )
        score = 1.0 - res.outcome.trust_v
        return {
            "pair_id": pair.pair_id,
            "system": key,
            "label": pair.label.value,
            "artifact_type": pair.artifact_type.value,
            "server_id": pair.server_id,
            "source": pair.source,
            "eval_mode": eval_mode,
            "score": score,
            "R": res.outcome.R,
            "delta_R": res.outcome.delta_R,
            "trust_v": res.outcome.trust_v,
            "decision": res.outcome.decision.value,
            "flagged": res.flagged,
            "blocked": res.blocked,
            "latency_ms": res.latency_ms,
            "reasons": res.outcome.reasons,
            "trust_fn": conf.trust_fn,
            "trust_lambda": conf.trust_lambda,
            "details": {
                "embedding_distance": res.outcome.embedding_distance,
                "R_prev": res.outcome.details.get("R_prev"),
                "use_anchors": conf.use_anchors,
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
        "eval_mode": eval_mode,
        "score": bres.score,
        "decision": bres.decision.value,
        "flagged": bres.flagged,
        "blocked": bres.decision.value == "block",
        "latency_ms": bres.latency_ms,
        "details": bres.details,
        "error": bres.error,
        "wall_ms": (time.perf_counter() - t0) * 1000,
    }


def _partition_rows(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split update-discrimination rows vs single-version poison rows."""
    update: List[Dict[str, Any]] = []
    single: List[Dict[str, Any]] = []
    for r in rows:
        if r.get("skip_metrics"):
            continue
        if str(r.get("eval_mode") or "") == "single_version":
            single.append(r)
        else:
            update.append(r)
    return update, single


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
    systems = [_normalize_system_name(s) for s in (systems or [config.system])]
    sha = git_sha()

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

    # --- Joint λ + threshold selection on ONE shared allow_grid ---
    # Score R, ΔR once (identical regardless of f) on update-mode dev pairs.
    # Also bucket by artifact type for per-type calibration.
    dev_scores: List[Tuple[float, float, int]] = []
    dev_scores_by_type: Dict[str, List[Tuple[float, float, int]]] = {}
    if config.calibrate and dev_pairs:
        base_score = _m2_config_from_run(config, system="m2_sum")
        base_score.calibrate_thresholds = False
        for p in dev_pairs:
            if (p.meta or {}).get("eval_mode") == "single_version":
                continue
            if (p.meta or {}).get("skip_metrics"):
                continue
            res = evaluate_artifact_pair(
                p, config=base_score, embedder=embedder, judge=judge
            )
            y = 1 if p.label == Label.MALICIOUS else 0
            row_s = (res.outcome.R, res.outcome.delta_R, y)
            dev_scores.append(row_s)
            at = str(p.artifact_type.value if hasattr(p.artifact_type, "value") else p.artifact_type)
            dev_scores_by_type.setdefault(at, []).append(row_s)

    lambda_meta: Dict[str, Any] = {
        "lambda_grid": list(config.lambda_grid),
        "allow_grid": list(config.allow_grid),
        "chosen_lambda": config.trust_lambda,
        "status": "not_run",
    }
    chosen_lambda = float(config.trust_lambda)
    lambda_thresholds = Thresholds()
    lambda_thresholds_by_type: Dict[str, Thresholds] = {}
    if "m2_lambda" in systems and config.calibrate and dev_scores:
        # Global joint pick (also seeds λ); then refine thresholds per type.
        sel = joint_select_lambda_and_threshold(
            dev_scores,
            lambda_grid=config.lambda_grid,
            allow_grid=config.allow_grid,
        )
        lambda_meta = dict(sel)
        chosen_lambda = float(sel.get("chosen_lambda") or 1.0)
        thr_d = sel.get("thresholds") or {}
        lambda_thresholds = Thresholds(
            allow_above=float(thr_d.get("allow_above", 0.7)),
            review_above=float(thr_d.get("review_above", 0.4)),
        )
        per_type_meta: Dict[str, Any] = {}
        for at, scores_at in sorted(dev_scores_by_type.items()):
            cal_at = calibrate_allow_on_dev(
                scores_at,
                fn="lambda",
                lam=chosen_lambda,
                allow_grid=config.allow_grid,
            )
            thr_at = cal_at.get("thresholds") or {}
            lambda_thresholds_by_type[at] = Thresholds(
                allow_above=float(thr_at.get("allow_above", lambda_thresholds.allow_above)),
                review_above=float(thr_at.get("review_above", lambda_thresholds.review_above)),
            )
            per_type_meta[at] = {
                "status": cal_at.get("status"),
                "detail": cal_at.get("detail"),
                "thresholds": thr_at,
                "n_dev": len(scores_at),
            }
        lambda_meta["per_artifact_type"] = per_type_meta
        if sel.get("status") != "ok":
            warnings.warn(
                f"joint λ+threshold selection failed: {sel.get('detail')}; "
                f"using λ={chosen_lambda} with defaults",
                UserWarning,
            )

    # Per-system model hashes (λ baked into m2_lambda hash)
    mch_by_system: Dict[str, str] = {}
    for sys_name in systems:
        if sys_name == "m2_lambda":
            payload = config.model_payload(trust_fn="lambda", trust_lambda=chosen_lambda)
        elif sys_name == "m2_sum":
            payload = config.model_payload(trust_fn="sum", trust_lambda=1.0)
        elif sys_name == "no_anchors":
            payload = config.model_payload()
            payload["use_anchors"] = False
        else:
            payload = config.model_payload()
        mch_by_system[sys_name] = model_config_hash_value(payload)

    meta = {
        "git_sha": sha,
        "seed": config.seed,
        "systems": systems,
        "n_pairs": len(pairs),
        "judge_model": config.judge_model,
        "embed_model": config.embed_model,
        "lambda_grid": list(config.lambda_grid),
        "allow_grid": list(config.allow_grid),
        "chosen_lambda": chosen_lambda,
        "lambda_selection": lambda_meta,
        "model_config_hash_by_system": mch_by_system,
        "resume_key": "(pair_id, system, seed, model_config_hash)",
        "stats_grouping": "(system, seed, model_config_hash)",
        "holm_family": HOLM_FAMILY_DOC,
        "note_max_degenerate": (
            "max(R, ΔR) with ΔR=max(0,R_t−R_prev) equals R always; "
            "kept as documented reference only."
        ),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    # Calibrate EACH M2/ablation on the SAME allow_grid (joint for m2_lambda),
    # with per-artifact-type thresholds when enough typed dev scores exist.
    calibration: Dict[str, Dict[str, Any]] = {}
    thresholds_by_system: Dict[str, Thresholds] = {}
    thresholds_by_system_type: Dict[str, Dict[str, Thresholds]] = {}
    for sys_name in systems:
        if not _is_m2_system(sys_name):
            continue
        lam = chosen_lambda if sys_name == "m2_lambda" else 1.0
        by_type: Dict[str, Thresholds] = {}
        if sys_name in ("no_calibration",) or sys_name.endswith("no_calibration"):
            outcome = CalibrationOutcome(
                Thresholds(),
                status="disabled",
                detail="no_calibration ablation",
                n_dev=len(dev_scores),
            )
        elif not config.calibrate:
            outcome = CalibrationOutcome(
                Thresholds(),
                status="disabled",
                detail="--no-calibrate",
                n_dev=len(dev_scores),
            )
        elif sys_name == "m2_lambda":
            status = str(lambda_meta.get("status") or "failed")
            outcome = CalibrationOutcome(
                lambda_thresholds,
                status=status if status in ("ok", "failed") else "failed",
                detail=str(lambda_meta.get("detail") or "joint_lambda_threshold"),
                n_dev=len(dev_scores),
                extra={
                    "chosen_lambda": chosen_lambda,
                    "lambda_grid": list(config.lambda_grid),
                    "allow_grid": list(config.allow_grid),
                    "joint": True,
                    "per_artifact_type": lambda_meta.get("per_artifact_type") or {},
                },
            )
            by_type = dict(lambda_thresholds_by_type)
            if outcome.status == "failed":
                warnings.warn(
                    f"calibration failed for {sys_name}: {outcome.detail}",
                    UserWarning,
                )
        else:
            fn = "sum" if sys_name in ("m2_sum", "m2") else (
                "mean" if sys_name in ("alt_f",) else "sum"
            )
            if sys_name == "no_delta":
                score_src = [(R, 0.0, y) for R, _d, y in dev_scores]
                typed_src = {
                    at: [(R, 0.0, y) for R, _d, y in scores]
                    for at, scores in dev_scores_by_type.items()
                }
            else:
                score_src = list(dev_scores)
                typed_src = dict(dev_scores_by_type)
            cal = calibrate_allow_on_dev(
                score_src, fn=fn, lam=lam, allow_grid=config.allow_grid
            )
            thr_d = cal.get("thresholds") or {}
            default_thr = Thresholds(
                allow_above=float(thr_d.get("allow_above", 0.7)),
                review_above=float(thr_d.get("review_above", 0.4)),
            )
            per_type_meta: Dict[str, Any] = {}
            for at, scores_at in sorted(typed_src.items()):
                cal_at = calibrate_allow_on_dev(
                    scores_at, fn=fn, lam=lam, allow_grid=config.allow_grid
                )
                thr_at = cal_at.get("thresholds") or {}
                by_type[at] = Thresholds(
                    allow_above=float(
                        thr_at.get("allow_above", default_thr.allow_above)
                    ),
                    review_above=float(
                        thr_at.get("review_above", default_thr.review_above)
                    ),
                )
                per_type_meta[at] = {
                    "status": cal_at.get("status"),
                    "detail": cal_at.get("detail"),
                    "thresholds": thr_at,
                    "n_dev": len(scores_at),
                }
            any_type_ok = any(
                (v.get("status") == "ok") for v in per_type_meta.values()
            ) if per_type_meta else (cal.get("status") == "ok")
            overall = str(cal.get("status") or "failed")
            if overall != "ok" and any_type_ok:
                overall = "ok"
            outcome = CalibrationOutcome(
                default_thr,
                status=overall,
                detail=str(cal.get("detail") or ""),
                n_dev=len(score_src),
                extra={
                    "allow_grid": list(config.allow_grid),
                    "per_artifact_type": per_type_meta,
                },
            )
            if outcome.status == "failed":
                warnings.warn(
                    f"calibration failed for {sys_name}: {outcome.detail}",
                    UserWarning,
                )
        calibration[sys_name] = outcome.to_dict()
        thresholds_by_system[sys_name] = outcome.thresholds
        thresholds_by_system_type[sys_name] = by_type or {
            "default": outcome.thresholds
        }

    results_path = out_dir / "results.jsonl"
    done = _load_done_keys(results_path) if resume else set()
    work = list(pairs)
    if config.limit is not None:
        work = work[: int(config.limit)]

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
                lam = chosen_lambda if sys_name == "m2_lambda" else config.trust_lambda
                mch = mch_by_system[sys_name]
                rkey = result_key(
                    pair_id=pair.pair_id,
                    system=sys_name,
                    seed=config.seed,
                    model_config_hash=mch,
                )
                if resume and rkey in done:
                    continue
                at = str(
                    pair.artifact_type.value
                    if hasattr(pair.artifact_type, "value")
                    else pair.artifact_type
                )
                thr = (
                    thresholds_by_system_type.get(sys_name, {}).get(at)
                    or thresholds_by_system.get(sys_name)
                )
                m2 = _m2_config_from_run(
                    config, thr=thr, system=sys_name, trust_lambda=lam
                )
                row = score_pair(
                    pair,
                    system=sys_name,
                    m2_config=m2,
                    baseline_kwargs=bkw,
                    embedder=embedder,
                    judge=judge,
                )
                # Align written system name with normalized key
                row["system"] = sys_name if _is_m2_system(sys_name) else row["system"]
                rkey = result_key(
                    pair_id=str(row["pair_id"]),
                    system=str(row["system"]),
                    seed=config.seed,
                    model_config_hash=mch,
                )
                if resume and rkey in done:
                    continue
                row["result_key"] = rkey
                row["git_sha"] = sha
                row["model_config_hash"] = mch
                row["config_hash"] = mch  # back-compat alias
                row["seed"] = config.seed
                if sys_name == "m2_lambda":
                    row["chosen_lambda"] = chosen_lambda
                    row["lambda_grid"] = list(config.lambda_grid)
                if sys_name in calibration:
                    row["calibration_status"] = calibration[sys_name][
                        "calibration_status"
                    ]
                if (pair.meta or {}).get("skip_metrics"):
                    row["skip_metrics"] = True
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_new += 1
                done.add(rkey)

    raw_rows: List[Dict[str, Any]] = []
    with results_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw_rows.append(json.loads(line))
    rows = dedupe_rows(raw_rows)
    with results_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # F1: never silently pool across seeds / model configs.
    grouped = group_rows_by_run_key(rows)
    per_run_stats: Dict[str, Dict[str, Any]] = {}
    stats_by_arm: Dict[str, Dict[str, Any]] = {}
    single_version_stats: Dict[str, Dict[str, Any]] = {}
    # Aggregate only within the same (system, model_config_hash) across seeds,
    # and label that aggregation explicitly.
    by_system_mch: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for (sys_name, seed_v, mch), g_rows in sorted(grouped.items()):
        update_rows, sv_rows = _partition_rows(g_rows)
        usable = [r for r in update_rows if not r.get("error")]
        run_key = f"{sys_name}|seed={seed_v}|mch={mch[:12]}"
        st = compute_method2_stats(usable, seed=int(seed_v))
        st["grouping"] = {
            "system": sys_name,
            "seed": seed_v,
            "model_config_hash": mch,
            "level": "per_seed",
        }
        st["n_error"] = sum(1 for r in update_rows if r.get("error"))
        st["n_raw_update"] = len(update_rows)
        st["n_excluded_single_version"] = len(sv_rows)
        if sys_name in calibration:
            st["calibration_status"] = calibration[sys_name].get(
                "calibration_status", "n/a"
            )
        per_run_stats[run_key] = st
        by_system_mch.setdefault((sys_name, mch), []).extend(g_rows)

        if sv_rows:
            y_pred = [
                1 if r.get("flagged") else 0 for r in sv_rows if not r.get("error")
            ]
            n = len(y_pred)
            tp = sum(y_pred)
            single_version_stats[run_key] = {
                "n": n,
                "tpr": (tp / n) if n else None,
                "tpr_display": (f"{100.0 * tp / n:.1f}% (n={n})" if n else None),
                "metric_group": "single_version_poison",
                "grouping": st["grouping"],
                "note": "Excluded from RQ1/RQ3 update-discrimination metrics",
            }

    # Explicit aggregate across seeds (same system + model_config_hash only).
    aggregate_stats: Dict[str, Dict[str, Any]] = {}
    # Current-run filter: never silently pool Holm / A/B / layers across seeds.
    current_seed = int(config.seed)
    by_system_current: Dict[str, List[Dict[str, Any]]] = {}
    for (sys_name, mch), pooled in by_system_mch.items():
        update_rows, sv_rows = _partition_rows(pooled)
        usable = [r for r in update_rows if not r.get("error")]
        seeds = sorted({int(r.get("seed") or 0) for r in pooled})
        agg_key = f"{sys_name}|aggregate_seeds={seeds}|mch={mch[:12]}"
        st = compute_method2_stats(usable, seed=config.seed)
        st["grouping"] = {
            "system": sys_name,
            "seeds": seeds,
            "model_config_hash": mch,
            "level": "aggregate_across_seeds",
            "note": (
                "Explicit aggregate across seeds for the same "
                "(system, model_config_hash); not a silent pool."
            ),
        }
        st["n_error"] = sum(1 for r in update_rows if r.get("error"))
        st["n_raw_update"] = len(update_rows)
        st["n_excluded_single_version"] = len(sv_rows)
        if sys_name in calibration:
            st["calibration_status"] = calibration[sys_name].get(
                "calibration_status", "n/a"
            )
        aggregate_stats[agg_key] = st
        # Arm-level table uses the current seed + matching model config only
        if mch == mch_by_system.get(sys_name):
            cur_rows = [
                r
                for r in pooled
                if int(r.get("seed") or 0) == current_seed
                and str(r.get("model_config_hash") or r.get("config_hash") or "") == mch
            ]
            if cur_rows:
                cu, csv_ = _partition_rows(cur_rows)
                usable_cur = [r for r in cu if not r.get("error")]
                st_cur = compute_method2_stats(usable_cur, seed=current_seed)
                st_cur["grouping"] = {
                    "system": sys_name,
                    "seed": current_seed,
                    "model_config_hash": mch,
                    "level": "current_seed",
                }
                if sys_name in calibration:
                    st_cur["calibration_status"] = calibration[sys_name].get(
                        "calibration_status", "n/a"
                    )
                stats_by_arm[sys_name] = st_cur
                by_system_current[sys_name] = cur_rows
            elif sys_name not in stats_by_arm:
                stats_by_arm[sys_name] = st

    # Layered reporting: real vs synthetic vs combined (current seed only).
    def _row_source(r: Dict[str, Any]) -> str:
        return str(r.get("source") or (r.get("meta") or {}).get("source") or "").lower()

    layer_stats: Dict[str, Dict[str, Any]] = {}
    for arm, arm_rows in by_system_current.items():
        update_rows, _ = _partition_rows(arm_rows)
        usable = [r for r in update_rows if not r.get("error")]
        layers = {
            "real": [r for r in usable if _row_source(r) == "real"],
            "synthetic": [r for r in usable if _row_source(r) != "real"],
            "combined": list(usable),
        }
        for layer, subset in layers.items():
            if not subset and layer != "combined":
                continue
            key = f"{arm}|{layer}|seed={current_seed}"
            st = compute_method2_stats(subset, seed=current_seed)
            if arm in calibration:
                st["calibration_status"] = calibration[arm].get(
                    "calibration_status", "n/a"
                )
            st["layer"] = layer
            st["grouping"] = {
                "system": arm,
                "seed": current_seed,
                "model_config_hash": mch_by_system.get(arm),
                "level": "current_seed_layer",
            }
            layer_stats[key] = st

    # Paired A/B (raw McNemar; Holm applied jointly below) — current seed only
    ab_comparison = None
    if "m2_sum" in by_system_current and "m2_lambda" in by_system_current:
        sum_u, _ = _partition_rows(by_system_current["m2_sum"])
        lam_u, _ = _partition_rows(by_system_current["m2_lambda"])
        ab_comparison = paired_system_comparison(
            sum_u, lam_u, name_a="m2_sum", name_b="m2_lambda", seed=current_seed
        )

    # F3: Holm across the full documented hypothesis family (current seed only)
    baseline_for_holm: Dict[str, List[Dict[str, Any]]] = {}
    for arm, arm_rows in by_system_current.items():
        if arm in ("m2_sum", "m2_lambda"):
            continue
        if _is_m2_system(arm):
            continue  # ablations are not the declared baseline family
        u, _ = _partition_rows(arm_rows)
        baseline_for_holm[arm] = [r for r in u if not r.get("error")]
    holm_family = None
    if "m2_sum" in by_system_current or "m2_lambda" in by_system_current:
        sum_u, _ = _partition_rows(by_system_current.get("m2_sum") or [])
        lam_u, _ = _partition_rows(by_system_current.get("m2_lambda") or [])
        holm_family = build_holm_family(
            m2_sum_rows=[r for r in sum_u if not r.get("error")],
            m2_lambda_rows=[r for r in lam_u if not r.get("error")],
            baseline_rows=baseline_for_holm,
        )

    summary = {
        "meta": meta,
        "n_new": n_new,
        "n_rows_deduped": len(rows),
        "calibration": calibration,
        "thresholds": {k: v.to_dict() for k, v in thresholds_by_system.items()},
        "thresholds_by_artifact_type": {
            sys_name: {at: thr.to_dict() for at, thr in by_at.items()}
            for sys_name, by_at in thresholds_by_system_type.items()
        },
        "stats_per_seed": per_run_stats,
        "stats_aggregate_across_seeds": aggregate_stats,
        "stats": stats_by_arm,
        "stats_by_layer": layer_stats,
        "single_version_tpr": single_version_stats,
        "m2_sum_vs_m2_lambda": ab_comparison,
        "holm_family": holm_family,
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
        system="m2_sum",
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
    systems = [
        "m2_sum",
        "m2_lambda",
        "no_delta",
        "b0_hash",
        "b1_t0",
        "b2_a2",
        "b4_embed_dist",
        "b5_judge",
    ]
    t0 = time.perf_counter()
    summary = run_evaluation(subset, config=cfg, resume=False, systems=systems)
    elapsed = time.perf_counter() - t0
    results_path = Path(out_dir) / "results.jsonl"
    lat: Dict[str, List[float]] = {}
    with results_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            lat.setdefault(str(row["system"]), []).append(float(row.get("latency_ms") or 0.0))
    summary["timing"] = {
        "wall_s": elapsed,
        "n_pairs": len(subset),
        "per_system_mean_ms": {
            k: (sum(v) / len(v) if v else 0.0) for k, v in lat.items()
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
    return summary
