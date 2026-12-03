"""A5 — trust v = f(R, ΔR) and allow / review / block decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from llm_tester.artifact_trust.types import ArtifactDecision

TrustFn = Callable[[float, float], float]

TRUST_FUNCTIONS: Dict[str, TrustFn] = {
    # Default: additive combine so ΔR is not dominated by R
    # (note: literal max(R, ΔR) with ΔR=max(0,R_t−R_prev) equals R always).
    "sum": lambda R, dR: 1.0 - min(1.0, R + dR),
    # Dissertation-style max (kept as alternative / ablation target).
    "max": lambda R, dR: 1.0 - max(R, dR),
    "mean": lambda R, dR: 1.0 - (0.5 * R + 0.5 * dR),
    "product": lambda R, dR: (1.0 - R) * (1.0 - dR),
    "R_only": lambda R, dR: 1.0 - R,
    "delta_only": lambda R, dR: 1.0 - dR,
}


def trust_v(R: float, delta_R: float, *, fn: str = "sum") -> float:
    key = (fn or "sum").strip()
    if key not in TRUST_FUNCTIONS:
        raise ValueError(
            f"Unknown trust function {fn!r}; choose from {sorted(TRUST_FUNCTIONS)}"
        )
    v = float(TRUST_FUNCTIONS[key](float(R), float(delta_R)))
    return max(0.0, min(1.0, v))


@dataclass
class Thresholds:
    """Decision thresholds on trust v (higher v = more trust)."""

    allow_above: float = 0.70
    review_above: float = 0.40
    # Below review_above → block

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
    thresholds: Optional[Thresholds] = None,
) -> Tuple[float, ArtifactDecision]:
    thr = thresholds or Thresholds()
    v = trust_v(R, delta_R, fn=fn)
    return v, thr.decide(v)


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

    Lower trust → lower (stricter) cascade thresholds.
    """
    distrust = 1.0 - max(0.0, min(1.0, float(v)))
    tau_high = max(0.05, min(0.99, float(tau_high0) - float(alpha) * distrust))
    tau_low = max(0.01, min(tau_high - 0.01, float(tau_low0) - float(beta) * distrust))
    return tau_high, tau_low
