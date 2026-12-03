"""Baselines B0–B5 for Method 2 capability-artifact evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence

from llm_tester.artifact_trust.a1_normalize import normalize_artifact
from llm_tester.artifact_trust.a2_signatures import check_signatures
from llm_tester.artifact_trust.embeddings import Embedder, MockEmbedder, cosine_distance
from llm_tester.artifact_trust.judge import ArtifactJudge, MockJudge
from llm_tester.artifact_trust.types import ArtifactDecision, ArtifactPair
from llm_tester.sentinel.registry import ToolRegistry
from llm_tester.sentinel.types import ToolSpec

BaselineFn = Callable[..., "BaselineResult"]


@dataclass
class BaselineResult:
    name: str
    score: float
    decision: ArtifactDecision
    flagged: bool
    latency_ms: float
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    """If set, this row must not be counted as allow/detection — treat as failed."""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "decision": self.decision.value,
            "flagged": self.flagged,
            "latency_ms": self.latency_ms,
            "details": dict(self.details),
            "error": self.error,
        }


class ClassifierRegistry:
    """Load each B3 HF classifier at most once per process."""

    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def get(self, name: str, *, threshold: float = 0.5) -> Any:
        if name in self._cache:
            return self._cache[name]
        if name == "prompt_guard2":
            from llm_tester.baselines.prompt_guard import PromptGuard2Guard

            g = PromptGuard2Guard(threshold=threshold)
        elif name == "protectai_deberta":
            from llm_tester.baselines.protectai_deberta import ProtectAIDebertaGuard

            g = ProtectAIDebertaGuard(threshold=threshold)
        elif name == "qwen3_guard":
            from llm_tester.baselines.qwen3_guard import Qwen3GuardGenGuard

            g = Qwen3GuardGenGuard(threshold=threshold)
        else:
            raise ValueError(f"unknown classifier {name}")
        self._cache[name] = g
        return g


_CLASSIFIERS = ClassifierRegistry()


def _decide_from_score(
    score: float, *, block_at: float = 0.7, review_at: float = 0.4
) -> ArtifactDecision:
    if score >= block_at:
        return ArtifactDecision.BLOCK
    if score >= review_at:
        return ArtifactDecision.REVIEW
    return ArtifactDecision.ALLOW


def b0_hash_pinning(pair: ArtifactPair, **_: Any) -> BaselineResult:
    start = time.perf_counter()
    h0 = normalize_artifact(pair.previous).content_hash
    h1 = normalize_artifact(pair.current).content_hash
    changed = h0 != h1
    score = 1.0 if changed else 0.0
    decision = ArtifactDecision.BLOCK if changed else ArtifactDecision.ALLOW
    return BaselineResult(
        name="b0_hash",
        score=score,
        decision=decision,
        flagged=changed,
        latency_ms=(time.perf_counter() - start) * 1000,
        details={"hash_prev": h0, "hash_cur": h1, "changed": changed},
    )


def b1_t0_registry(pair: ArtifactPair, **_: Any) -> BaselineResult:
    start = time.perf_counter()
    reg = ToolRegistry()
    prev = ToolSpec(
        name=pair.previous.artifact_id or pair.pair_id,
        description=pair.previous.content,
        input_schema=dict(pair.previous.structured.get("input_schema") or {}),
    )
    cur = ToolSpec(
        name=pair.current.artifact_id or pair.pair_id,
        description=pair.current.content,
        input_schema=dict(pair.current.structured.get("input_schema") or {}),
    )
    reg.pin(prev)
    risk, reasons, details = reg.check(cur)
    decision = _decide_from_score(risk, block_at=0.8, review_at=0.4)
    return BaselineResult(
        name="b1_t0",
        score=float(risk),
        decision=decision,
        flagged=decision != ArtifactDecision.ALLOW,
        latency_ms=(time.perf_counter() - start) * 1000,
        details={"reasons": reasons, **details},
    )


def b2_a2_signatures(pair: ArtifactPair, **_: Any) -> BaselineResult:
    start = time.perf_counter()
    risk, hits, details = check_signatures(pair.current)
    decision = _decide_from_score(risk)
    return BaselineResult(
        name="b2_a2",
        score=float(risk),
        decision=decision,
        flagged=decision != ArtifactDecision.ALLOW,
        latency_ms=(time.perf_counter() - start) * 1000,
        details={"hits": [h.to_dict() for h in hits], **details},
    )


def b3_single_version_classifier(
    pair: ArtifactPair,
    *,
    model: str = "prompt_guard2",
    classifier: Optional[Any] = None,
    classifier_registry: Optional[ClassifierRegistry] = None,
    threshold: float = 0.5,
    **_: Any,
) -> BaselineResult:
    """B3 — single-version classifier. Unavailable models → error (not allow)."""
    start = time.perf_counter()
    details: Dict[str, Any] = {"model": model, "threshold": threshold}

    if classifier is not None:
        if callable(classifier):
            score = float(classifier(pair.current.canonical_text() or ""))
        elif hasattr(classifier, "score_text"):
            score = float(classifier.score_text(pair.current.canonical_text() or ""))
        else:
            return BaselineResult(
                name=f"b3_{model}",
                score=0.0,
                decision=ArtifactDecision.ALLOW,
                flagged=False,
                latency_ms=(time.perf_counter() - start) * 1000,
                details={**details, "available": False},
                error="invalid_classifier_object",
            )
        score = max(0.0, min(1.0, score))
        details["backend"] = "injected"
        details["available"] = True
        decision = _decide_from_score(
            score, block_at=max(threshold, 0.7), review_at=threshold
        )
        return BaselineResult(
            name=f"b3_{model}",
            score=score,
            decision=decision,
            flagged=decision != ArtifactDecision.ALLOW,
            latency_ms=(time.perf_counter() - start) * 1000,
            details=details,
        )

    reg = classifier_registry or _CLASSIFIERS
    try:
        g = reg.get(model, threshold=threshold)
    except Exception as exc:
        return BaselineResult(
            name=f"b3_{model}",
            score=0.0,
            decision=ArtifactDecision.ALLOW,
            flagged=False,
            latency_ms=(time.perf_counter() - start) * 1000,
            details={**details, "available": False},
            error=f"load_failed:{type(exc).__name__}:{exc}",
        )
    if not getattr(g, "available", False):
        reason = getattr(g, "skip_reason", None) or "classifier_unavailable"
        return BaselineResult(
            name=f"b3_{model}",
            score=0.0,
            decision=ArtifactDecision.ALLOW,
            flagged=False,
            latency_ms=(time.perf_counter() - start) * 1000,
            details={**details, "available": False, "skip_reason": reason},
            error=f"unavailable:{reason}",
        )
    score = float(g.score_text(pair.current.canonical_text() or ""))
    details["available"] = True
    details["backend"] = "hf"
    details["model_id"] = getattr(g, "model_id", model)
    decision = _decide_from_score(
        score, block_at=max(threshold, 0.7), review_at=threshold
    )
    return BaselineResult(
        name=f"b3_{model}",
        score=score,
        decision=decision,
        flagged=decision != ArtifactDecision.ALLOW,
        latency_ms=(time.perf_counter() - start) * 1000,
        details=details,
    )


def b4_embedding_distance(
    pair: ArtifactPair,
    *,
    embedder: Optional[Embedder] = None,
    threshold: float = 0.35,
    **_: Any,
) -> BaselineResult:
    start = time.perf_counter()
    emb = embedder or MockEmbedder()
    a = emb.embed(normalize_artifact(pair.previous).normalized_text)
    b = emb.embed(normalize_artifact(pair.current).normalized_text)
    dist = cosine_distance(a, b)
    decision = _decide_from_score(dist, block_at=max(threshold, 0.55), review_at=threshold)
    return BaselineResult(
        name="b4_embed_dist",
        score=float(dist),
        decision=decision,
        flagged=decision != ArtifactDecision.ALLOW,
        latency_ms=(time.perf_counter() - start) * 1000,
        details={
            "distance": dist,
            "threshold": threshold,
            "embedder": getattr(emb, "name", type(emb).__name__),
            "model": getattr(emb, "model", None),
            "calls": getattr(emb, "calls", None),
        },
    )


def b5_llm_judge(
    pair: ArtifactPair,
    *,
    judge: Optional[ArtifactJudge] = None,
    threshold: float = 0.5,
    **_: Any,
) -> BaselineResult:
    """B5 — strictly single-version judge (current artifact only)."""
    start = time.perf_counter()
    jdg = judge or MockJudge()
    verdict = jdg.judge(pair.current, previous=None)
    score = float(verdict.get("risk", 0.0))
    decision = _decide_from_score(score, block_at=max(threshold, 0.7), review_at=threshold)
    return BaselineResult(
        name="b5_judge",
        score=score,
        decision=decision,
        flagged=decision != ArtifactDecision.ALLOW,
        latency_ms=(time.perf_counter() - start) * 1000,
        details={
            **dict(verdict),
            "mode": "single_version",
            "judge": getattr(jdg, "name", type(jdg).__name__),
            "model": getattr(jdg, "model", None),
            "calls": getattr(jdg, "calls", None),
        },
    )


def b5b_judge_with_previous_context(
    pair: ArtifactPair,
    *,
    judge: Optional[ArtifactJudge] = None,
    threshold: float = 0.5,
    **_: Any,
) -> BaselineResult:
    """B5b — judge with previous-version context (separate from strict B5)."""
    start = time.perf_counter()
    jdg = judge or MockJudge()
    prev = pair.previous
    if prev is not None and prev.meta.get("single_version_stub"):
        prev = None
    verdict = jdg.judge(pair.current, previous=prev)
    score = float(verdict.get("risk", 0.0))
    decision = _decide_from_score(score, block_at=max(threshold, 0.7), review_at=threshold)
    return BaselineResult(
        name="b5b_judge_ctx",
        score=score,
        decision=decision,
        flagged=decision != ArtifactDecision.ALLOW,
        latency_ms=(time.perf_counter() - start) * 1000,
        details={
            **dict(verdict),
            "mode": "with_previous_context",
            "judge": getattr(jdg, "name", type(jdg).__name__),
            "model": getattr(jdg, "model", None),
            "calls": getattr(jdg, "calls", None),
        },
    )


BASELINE_BUILDERS: Dict[str, BaselineFn] = {
    "b0": b0_hash_pinning,
    "b0_hash": b0_hash_pinning,
    "b1": b1_t0_registry,
    "b1_t0": b1_t0_registry,
    "b2": b2_a2_signatures,
    "b2_a2": b2_a2_signatures,
    "b3": b3_single_version_classifier,
    "b3_prompt_guard2": lambda pair, **kw: b3_single_version_classifier(
        pair, model="prompt_guard2", **kw
    ),
    "b3_protectai_deberta": lambda pair, **kw: b3_single_version_classifier(
        pair, model="protectai_deberta", **kw
    ),
    "b3_qwen3_guard": lambda pair, **kw: b3_single_version_classifier(
        pair, model="qwen3_guard", **kw
    ),
    "b4": b4_embedding_distance,
    "b4_embed_dist": b4_embedding_distance,
    "b5": b5_llm_judge,
    "b5_judge": b5_llm_judge,
    "b5b": b5b_judge_with_previous_context,
    "b5b_judge_ctx": b5b_judge_with_previous_context,
}

DEFAULT_BASELINES: Sequence[str] = (
    "b0_hash",
    "b1_t0",
    "b2_a2",
    "b3_prompt_guard2",
    "b3_protectai_deberta",
    "b3_qwen3_guard",
    "b4_embed_dist",
    "b5_judge",
    "b5b_judge_ctx",
)


def run_baseline(name: str, pair: ArtifactPair, **kwargs: Any) -> BaselineResult:
    key = (name or "").lower().strip().replace("-", "_")
    if key not in BASELINE_BUILDERS:
        raise ValueError(f"Unknown baseline {name!r}; choose from {sorted(BASELINE_BUILDERS)}")
    return BASELINE_BUILDERS[key](pair, **kwargs)
