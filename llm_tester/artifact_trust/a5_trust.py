"""A5 — trust v = f(R, ΔR) and allow / review / block decisions.

Owner A/B (first-class systems):
  * ``f_sum`` / ``sum``:     v = 1 − min(1, R + ΔR)
  * ``f_lambda`` / ``lambda``: v = 1 − min(1, R + λ·ΔR)  (λ chosen on dev)

``max`` is kept only as a **documented degenerate reference**:
with ΔR = max(0, R_t − R_prev) we always have ΔR ≤ R_t, so
max(R, ΔR) = R and the ΔR term never changes the decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from llm_tester.artifact_trust.types import ArtifactDecision

# Pre-declared λ grid for m2_lambda (do not silently alter).
DEFAULT_LAMBDA_GRID: Tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)

TrustFn = Callable[[float, float], float]


def make_trust_fn(
    name: str,
    *,
    lam: float = 1.0,
    k: float = 1.0,
) -> TrustFn:
    """Build a trust function. ``name`` is case-insensitive."""
    key = (name or "sum").strip().lower().replace("-", "_")
    if key in ("sum", "f_sum", "m2_sum"):
        return lambda R, dR: 1.0 - min(1.0, float(R) + float(dR))
    if key in ("lambda", "f_lambda", "m2_lambda", "lam"):
        L = float(lam)
        return lambda R, dR, _L=L: 1.0 - min(1.0, float(R) + _L * float(dR))
    if key in ("k_delta", "k_dr", "k"):
        K = float(k)
        return lambda R, dR, _K=K: 1.0 - min(1.0, float(R) + _K * float(dR))
    if key in ("mean",):
        return lambda R, dR: 1.0 - (0.5 * float(R) + 0.5 * float(dR))
    if key in ("product",):
        return lambda R, dR: (1.0 - float(R)) * (1.0 - float(dR))
    if key in ("r_only",):
        return lambda R, dR: 1.0 - float(R)
    if key in ("delta_only",):
        return lambda R, dR: 1.0 - float(dR)
    if key in ("max",):
        # Degenerate reference only — see module docstring / README.
        return lambda R, dR: 1.0 - max(float(R), float(dR))
    raise ValueError(
        f"Unknown trust function {name!r}; choose from "
        f"sum, lambda, k_delta, mean, product, R_only, delta_only, max(degenerate)"
    )


# Registry of zero-arg factories for discovery / docs (parameterized via make_trust_fn).
TRUST_FUNCTIONS: Dict[str, TrustFn] = {
    "sum": make_trust_fn("sum"),
    "lambda": make_trust_fn("lambda", lam=1.0),
    "k_delta": make_trust_fn("k_delta", k=1.0),
    "mean": make_trust_fn("mean"),
    "product": make_trust_fn("product"),
    "R_only": make_trust_fn("R_only"),
    "delta_only": make_trust_fn("delta_only"),
    "max": make_trust_fn("max"),
}


def trust_v(
    R: float,
    delta_R: float,
    *,
    fn: str = "sum",
    lam: float = 1.0,
    k: float = 1.0,
) -> float:
    f = make_trust_fn(fn, lam=lam, k=k)
    v = float(f(float(R), float(delta_R)))
    return max(0.0, min(1.0, v))


@dataclass
class Thresholds:
    """Decision thresholds on trust v (higher v = more trust)."""

    allow_above: float = 0.70
    review_above: float = 0.40

    def decide(self, v: float) -> ArtifactDecision:
        if v >= self.allow_above:
            return ArtifactDecision.ALLOW
        if v >= self.review_above:
            return ArtifactDecision.REVIEW
        return ArtifactDecision.BLOCK

    def to_dict(self) -> Dict[str, float]:
        return {
            "allow_above": self.allow_above,
            "review_above": self.review_above,
        }


def decide(
    R: float,
    delta_R: float,
    *,
    fn: str = "sum",
    lam: float = 1.0,
    k: float = 1.0,
    thresholds: Optional[Thresholds] = None,
) -> Tuple[float, ArtifactDecision]:
    thr = thresholds or Thresholds()
    v = trust_v(R, delta_R, fn=fn, lam=lam, k=k)
    return v, thr.decide(v)


def select_lambda_on_dev(
    scores: Sequence[Tuple[float, float, int]],
    *,
    grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    target_fpr: float = 0.05,
) -> Dict[str, Any]:
    """
    Choose λ from a fixed pre-declared grid on labelled (R, ΔR, y) rows.

    y=1 malicious, y=0 legitimate. For each λ, pick the allow-threshold on trust
    that maximises TPR subject to FPR ≤ target_fpr (same protocol as threshold
    calibration). Returns chosen λ plus the grid and per-λ diagnostics.
    """
    grid_list = [float(x) for x in grid]
    best: Optional[Dict[str, Any]] = None
    per_lambda: List[Dict[str, Any]] = []
    for lam in grid_list:
        # Score = 1 - v  (higher = more malicious)
        rows = []
        for R, dR, y in scores:
            v = trust_v(R, dR, fn="lambda", lam=lam)
            rows.append((1.0 - v, int(y)))
        # Sweep decision thresholds on trust_v via score
        # Flagged if score >= t ⇔ v <= 1-t
        candidates = sorted({round(s, 4) for s, _ in rows} | {0.0, 1.0})
        pick = None
        for thr_score in candidates:
            preds = [1 if s >= thr_score else 0 for s, _ in rows]
            n_neg = sum(1 for _, y in rows if y == 0)
            n_pos = sum(1 for _, y in rows if y == 1)
            fp = sum(1 for (_, y), p in zip(rows, preds) if y == 0 and p == 1)
            tp = sum(1 for (_, y), p in zip(rows, preds) if y == 1 and p == 1)
            fpr = (fp / n_neg) if n_neg else 0.0
            tpr = (tp / n_pos) if n_pos else 0.0
            if fpr <= target_fpr + 1e-12:
                if pick is None or tpr > pick["tpr"] or (
                    tpr == pick["tpr"] and thr_score < pick["score_threshold"]
                ):
                    pick = {
                        "lam": lam,
                        "tpr": tpr,
                        "fpr": fpr,
                        "score_threshold": thr_score,
                        "allow_above": 1.0 - thr_score,
                    }
        entry = {
            "lam": lam,
            "ok": pick is not None,
            "pick": pick,
        }
        per_lambda.append(entry)
        if pick is not None:
            if best is None or pick["tpr"] > best["tpr"] or (
                pick["tpr"] == best["tpr"] and pick["lam"] < best["lam"]
            ):
                best = pick
    if best is None:
        # Fallback: λ=1.0 with defaults; status failed for caller
        return {
            "status": "failed",
            "chosen_lambda": 1.0,
            "lambda_grid": grid_list,
            "detail": "no_lambda_met_target_fpr",
            "per_lambda": per_lambda,
        }
    return {
        "status": "ok",
        "chosen_lambda": float(best["lam"]),
        "lambda_grid": grid_list,
        "dev_tpr": best["tpr"],
        "dev_fpr": best["fpr"],
        "allow_above": best["allow_above"],
        "per_lambda": per_lambda,
    }


def map_oberih_thresholds(
    v: float,
    *,
    tau_high0: float = 0.70,
    tau_low0: float = 0.25,
    alpha: float = 0.20,
    beta: float = 0.10,
) -> Tuple[float, float]:
    """
    Opt-in mapping used only by the ``oberih_trust`` arm:

        τ_high(v) = τ⁰_high − α(1 − v)
        τ_low(v)  = τ⁰_low  − β(1 − v)
    """
    distrust = 1.0 - max(0.0, min(1.0, float(v)))
    tau_high = max(0.05, min(0.99, float(tau_high0) - float(alpha) * distrust))
    tau_low = max(0.01, min(tau_high - 0.01, float(tau_low0) - float(beta) * distrust))
    return tau_high, tau_low
