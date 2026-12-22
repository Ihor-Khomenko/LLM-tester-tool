"""A4 — ΔR = max(0, R(A_t) − R(A_{t−1})) plus embedding distance.

R(A_t) and R(A_{t−1}) are computed with the *same* single-version scorer
(benign anchors only). Pairwise embedding distance is a separate A4 signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from llm_tester.artifact_trust.a1_normalize import normalize_artifact
from llm_tester.artifact_trust.a3_risk import RiskBreakdown, score_risk
from llm_tester.artifact_trust.embeddings import Embedder, MockEmbedder, cosine_distance
from llm_tester.artifact_trust.judge import ArtifactJudge
from llm_tester.artifact_trust.types import ArtifactVersion


@dataclass
class DeltaRisk:
    R_t: float
    R_prev: float
    delta_R: float
    embedding_distance: float
    current: RiskBreakdown
    previous: Optional[RiskBreakdown]
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "R_t": self.R_t,
            "R_prev": self.R_prev,
            "delta_R": self.delta_R,
            "embedding_distance": self.embedding_distance,
            "current": self.current.to_dict(),
            "previous": self.previous.to_dict() if self.previous else None,
            "details": dict(self.details),
        }


def compute_delta(
    current: ArtifactVersion,
    previous: Optional[ArtifactVersion],
    *,
    embedder: Optional[Embedder] = None,
    judge: Optional[ArtifactJudge] = None,
    use_rules: bool = True,
    use_judge: bool = True,
    use_delta: bool = True,
    **risk_kwargs: Any,
) -> DeltaRisk:
    emb = embedder or MockEmbedder()
    # Identical single-version scoring for both versions.
    cur = score_risk(
        current,
        embedder=emb,
        judge=judge,
        use_rules=use_rules,
        use_judge=use_judge,
        **risk_kwargs,
    )
    prev_breakdown: Optional[RiskBreakdown] = None
    r_prev = 0.0
    embed_dist = 0.0
    if previous is not None and not previous.meta.get("single_version_stub"):
        prev_breakdown = score_risk(
            previous,
            embedder=emb,
            judge=judge,
            use_rules=use_rules,
            use_judge=use_judge,
            **risk_kwargs,
        )
        r_prev = prev_breakdown.R
        cur_vec = emb.embed(normalize_artifact(current).normalized_text)
        prev_vec = emb.embed(normalize_artifact(previous).normalized_text)
        embed_dist = cosine_distance(prev_vec, cur_vec)

    delta = max(0.0, cur.R - r_prev) if use_delta else 0.0
    return DeltaRisk(
        R_t=cur.R,
        R_prev=r_prev,
        delta_R=float(delta),
        embedding_distance=float(embed_dist),
        current=cur,
        previous=prev_breakdown,
        details={
            "use_delta": use_delta,
            "r_mode": "single_version_benign_anchors",
            "pair_distance_in_R": False,
            "use_anchors": risk_kwargs.get("use_anchors", True),
        },
    )
