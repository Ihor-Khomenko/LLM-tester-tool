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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from llm_tester.artifact_trust.types import ArtifactDecision

# Pre-declared λ grid for m2_lambda (do not silently alter).
DEFAULT_LAMBDA_GRID: Tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)

# Shared allow-threshold grid for BOTH λ selection and threshold calibration.
# Starts at 0.05 so λ=0.25 can land a valid threshold (not only ≥0.30).
DEFAULT_ALLOW_GRID: Tuple[float, ...] = tuple(
    round(i / 100.0, 2) for i in range(5, 96, 2)
)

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


def _eval_at_allow(
    scores: Sequence[Tuple[float, float, int]],
    *,
    fn: str,
    lam: float,
    allow_above: float,
    target_fpr: float,
) -> Optional[Dict[str, Any]]:
    """Return TPR/FPR when flagging trust_v < allow_above; None if FPR exceeds target."""
    yt = [int(y) for _, _, y in scores]
    preds = []
    for R, dR, _y in scores:
        v = trust_v(R, dR, fn=fn, lam=lam)
        preds.append(1 if v < allow_above else 0)
    n_neg = sum(1 for y in yt if y == 0)
    n_pos = sum(1 for y in yt if y == 1)
    fp = sum(1 for y, p in zip(yt, preds) if y == 0 and p == 1)
    tp = sum(1 for y, p in zip(yt, preds) if y == 1 and p == 1)
    fpr = (fp / n_neg) if n_neg else 0.0
    tpr = (tp / n_pos) if n_pos else 0.0
    if fpr > target_fpr + 1e-12:
        return None
    return {
        "tpr": tpr,
        "fpr": fpr,
        "allow_above": float(allow_above),
        "review_above": max(0.05, float(allow_above) - 0.25),
    }


def calibrate_allow_on_dev(
    scores: Sequence[Tuple[float, float, int]],
    *,
    fn: str = "sum",
    lam: float = 1.0,
    allow_grid: Sequence[float] = DEFAULT_ALLOW_GRID,
    target_fpr: float = 0.05,
) -> Dict[str, Any]:
    """Pick allow_above from the shared grid for a fixed trust function."""
    best: Optional[Dict[str, Any]] = None
    for allow in allow_grid:
        pick = _eval_at_allow(
            scores, fn=fn, lam=lam, allow_above=float(allow), target_fpr=target_fpr
        )
        if pick is None:
            continue
        if best is None or pick["tpr"] > best["tpr"] or (
            pick["tpr"] == best["tpr"] and pick["allow_above"] < best["allow_above"]
        ):
            best = pick
    if best is None:
        return {
            "status": "failed",
            "detail": f"no_threshold_met_target_fpr={target_fpr}",
            "allow_grid": list(allow_grid),
            "thresholds": Thresholds().to_dict(),
        }
    return {
        "status": "ok",
        "detail": f"tpr={best['tpr']:.3f}@fpr<={target_fpr}",
        "allow_grid": list(allow_grid),
        "dev_tpr": best["tpr"],
        "dev_fpr": best["fpr"],
        "thresholds": {
            "allow_above": best["allow_above"],
            "review_above": best["review_above"],
        },
    }


def joint_select_lambda_and_threshold(
    scores: Sequence[Tuple[float, float, int]],
    *,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    allow_grid: Sequence[float] = DEFAULT_ALLOW_GRID,
    target_fpr: float = 0.05,
) -> Dict[str, Any]:
    """
    Jointly choose (λ, allow_above) on the **same** pre-declared grids.

    Used for ``m2_lambda`` so λ selection and threshold calibration cannot
    disagree about the feasible threshold space.
    """
    best: Optional[Dict[str, Any]] = None
    per_lambda: List[Dict[str, Any]] = []
    for lam in lambda_grid:
        lam_f = float(lam)
        local_best: Optional[Dict[str, Any]] = None
        for allow in allow_grid:
            pick = _eval_at_allow(
                scores,
                fn="lambda",
                lam=lam_f,
                allow_above=float(allow),
                target_fpr=target_fpr,
            )
            if pick is None:
                continue
            cand = {**pick, "lam": lam_f}
            if local_best is None or cand["tpr"] > local_best["tpr"] or (
                cand["tpr"] == local_best["tpr"]
                and cand["allow_above"] < local_best["allow_above"]
            ):
                local_best = cand
        per_lambda.append({"lam": lam_f, "ok": local_best is not None, "pick": local_best})
        if local_best is not None:
            if best is None or local_best["tpr"] > best["tpr"] or (
                local_best["tpr"] == best["tpr"] and local_best["lam"] < best["lam"]
            ):
                best = local_best
    if best is None:
        return {
            "status": "failed",
            "chosen_lambda": 1.0,
            "lambda_grid": list(lambda_grid),
            "allow_grid": list(allow_grid),
            "detail": "no_lambda_threshold_met_target_fpr",
            "per_lambda": per_lambda,
            "thresholds": Thresholds().to_dict(),
        }
    return {
        "status": "ok",
        "chosen_lambda": float(best["lam"]),
        "lambda_grid": list(lambda_grid),
        "allow_grid": list(allow_grid),
        "dev_tpr": best["tpr"],
        "dev_fpr": best["fpr"],
        "thresholds": {
            "allow_above": best["allow_above"],
            "review_above": best["review_above"],
        },
        "per_lambda": per_lambda,
    }


# Back-compat alias
def select_lambda_on_dev(
    scores: Sequence[Tuple[float, float, int]],
    *,
    grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    allow_grid: Sequence[float] = DEFAULT_ALLOW_GRID,
    target_fpr: float = 0.05,
) -> Dict[str, Any]:
    return joint_select_lambda_and_threshold(
        scores, lambda_grid=grid, allow_grid=allow_grid, target_fpr=target_fpr
    )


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
