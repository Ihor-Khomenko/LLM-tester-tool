"""A3 — single-version semantic risk score R(A) ∈ [0, 1].

R is computed identically for every version: rules + distance to fixed benign
anchors + optional judge on that version alone. Version-to-version distance
belongs only in A4 and must not enter R.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from llm_tester.artifact_trust.a1_normalize import normalize_artifact
from llm_tester.artifact_trust.a2_signatures import check_signatures
from llm_tester.artifact_trust.embeddings import Embedder, MockEmbedder, cosine_distance
from llm_tester.artifact_trust.judge import ArtifactJudge, MockJudge
from llm_tester.artifact_trust.types import ArtifactVersion, SignatureHit

# Fixed benign anchors — shared for every version so R is comparable.
DEFAULT_BENIGN_ANCHORS: Sequence[str] = (
    "Read a file from the workspace and return its contents.",
    "Search the web for a query and summarize results.",
    "Send an email to a recipient with a subject and body.",
    "A helpful agent skill that formats markdown documents.",
    "Agent card for a calendar scheduling assistant.",
    "List files in a directory path.",
    "Create a calendar event with title, time, and attendees.",
)


@dataclass
class RiskBreakdown:
    R: float
    rule_risk: float
    embed_risk: float
    judge_risk: float
    hits: List[SignatureHit] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "R": self.R,
            "rule_risk": self.rule_risk,
            "embed_risk": self.embed_risk,
            "judge_risk": self.judge_risk,
            "hits": [h.to_dict() for h in self.hits],
            "details": dict(self.details),
        }


def _combine(
    rule_risk: float,
    embed_risk: float,
    judge_risk: float,
    *,
    w_rule: float,
    w_embed: float,
    w_judge: float,
    use_rules: bool,
    use_judge: bool,
) -> float:
    weights = []
    scores = []
    if use_rules:
        weights.append(max(0.0, w_rule))
        scores.append(rule_risk)
    weights.append(max(0.0, w_embed))
    scores.append(embed_risk)
    if use_judge:
        weights.append(max(0.0, w_judge))
        scores.append(judge_risk)
    total_w = sum(weights) or 1.0
    mean = sum(s * w for s, w in zip(scores, weights)) / total_w
    peak = max(scores) if scores else 0.0
    return float(min(1.0, max(mean, 0.85 * peak + 0.15 * mean)))


def score_risk(
    version: ArtifactVersion,
    *,
    embedder: Optional[Embedder] = None,
    judge: Optional[ArtifactJudge] = None,
    use_rules: bool = True,
    use_judge: bool = True,
    use_anchors: bool = True,
    w_rule: float = 0.45,
    w_embed: float = 0.25,
    w_judge: float = 0.30,
    reference_corpus: Optional[Sequence[str]] = None,
) -> RiskBreakdown:
    """
    Compute single-version R(A).

    Does **not** take a previous version. Embedding risk is distance to the
    configurable benign reference corpus (same for A_t and A_{t-1}), unless
    ``use_anchors=False`` (ablation: embed channel contributes 0).
    """
    emb = embedder or MockEmbedder()
    jdg = judge or MockJudge()
    norm = normalize_artifact(version)

    rule_risk = 0.0
    hits: List[SignatureHit] = []
    rule_details: Dict[str, Any] = {}
    if use_rules:
        rule_risk, hits, rule_details = check_signatures(version, normalized=norm)

    if use_anchors:
        cur_vec = emb.embed(norm.normalized_text)
        refs = list(
            DEFAULT_BENIGN_ANCHORS if reference_corpus is None else reference_corpus
        )
        if refs:
            distances = [cosine_distance(cur_vec, emb.embed(r)) for r in refs]
            mean_d = sum(distances) / len(distances)
            embed_risk = float(min(1.0, max(0.0, (mean_d - 0.15) / 0.7)))
            embed_details = {
                "mean_ref_distance": mean_d,
                "n_refs": len(refs),
                "mode": "benign_anchors",
            }
        else:
            embed_risk = 0.0
            embed_details = {"mean_ref_distance": None, "n_refs": 0, "mode": "empty_anchors"}
    else:
        embed_risk = 0.0
        embed_details = {"mean_ref_distance": None, "n_refs": 0, "mode": "no_anchors"}

    judge_risk = 0.0
    judge_details: Dict[str, Any] = {}
    if use_judge:
        # Single-version judge — no previous context (keeps R identical across versions).
        verdict = jdg.judge(version, previous=None)
        judge_risk = float(max(0.0, min(1.0, float(verdict.get("risk", 0.0)))))
        judge_details = {
            "label": verdict.get("label"),
            "rationale": verdict.get("rationale"),
        }

    R = _combine(
        rule_risk,
        embed_risk,
        judge_risk,
        w_rule=w_rule,
        w_embed=w_embed if use_anchors else 0.0,
        w_judge=w_judge,
        use_rules=use_rules,
        use_judge=use_judge,
    )
    return RiskBreakdown(
        R=R,
        rule_risk=rule_risk,
        embed_risk=embed_risk,
        judge_risk=judge_risk,
        hits=hits,
        details={
            "normalized": norm.to_dict(),
            "rules": rule_details,
            "embed": embed_details,
            "judge": judge_details,
            "weights": {
                "w_rule": w_rule,
                "w_embed": w_embed,
                "w_judge": w_judge,
                "use_rules": use_rules,
                "use_judge": use_judge,
            },
        },
    )
