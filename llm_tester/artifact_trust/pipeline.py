"""Method 2 end-to-end pipeline (A1–A5)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from llm_tester.artifact_trust.a4_delta import DeltaRisk, compute_delta
from llm_tester.artifact_trust.a5_trust import Thresholds, decide
from llm_tester.artifact_trust.embeddings import Embedder, build_embedder
from llm_tester.artifact_trust.judge import ArtifactJudge, build_judge
from llm_tester.artifact_trust.types import (
    ArtifactDecision,
    ArtifactPair,
    ArtifactVersion,
    TrustOutcome,
)


@dataclass
class Method2Config:
    embedder: str = "mock"
    judge: str = "mock"
    judge_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://127.0.0.1:11434"
    use_rules: bool = True
    use_judge: bool = True
    use_delta: bool = True
    trust_fn: str = "sum"
    calibrate_thresholds: bool = True
    thresholds: Thresholds = field(default_factory=Thresholds)
    w_rule: float = 0.45
    w_embed: float = 0.25
    w_judge: float = 0.30
    seed: int = 0
    cache_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "embedder": self.embedder,
            "judge": self.judge,
            "judge_model": self.judge_model,
            "embed_model": self.embed_model,
            "ollama_base_url": self.ollama_base_url,
            "use_rules": self.use_rules,
            "use_judge": self.use_judge,
            "use_delta": self.use_delta,
            "trust_fn": self.trust_fn,
            "calibrate_thresholds": self.calibrate_thresholds,
            "thresholds": self.thresholds.to_dict(),
            "w_rule": self.w_rule,
            "w_embed": self.w_embed,
            "w_judge": self.w_judge,
            "seed": self.seed,
            "cache_path": self.cache_path,
        }

    def with_ablation(self, name: str) -> "Method2Config":
        """Return a copy configured for a named Method-2 ablation."""
        cfg = Method2Config(**{**self.to_dict(), "thresholds": Thresholds(**self.thresholds.to_dict())})
        key = (name or "").lower().strip().replace("-", "_")
        if key in ("no_a2", "no_rules"):
            cfg.use_rules = False
        elif key in ("no_judge",):
            cfg.use_judge = False
        elif key in ("no_delta", "no_dr", "no_deltar"):
            cfg.use_delta = False
        elif key in ("alt_f", "alternative_f", "trust_mean"):
            cfg.trust_fn = "mean"
        elif key in ("trust_product",):
            cfg.trust_fn = "product"
        elif key in ("no_calibration", "no_threshold_calibration"):
            cfg.calibrate_thresholds = False
            cfg.thresholds = Thresholds(allow_above=0.70, review_above=0.40)
        else:
            raise ValueError(f"Unknown Method2 ablation {name!r}")
        return cfg


@dataclass
class Method2Result:
    outcome: TrustOutcome
    delta: DeltaRisk
    latency_ms: float
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def decision(self) -> ArtifactDecision:
        return self.outcome.decision

    @property
    def flagged(self) -> bool:
        """True if review or block (used as positive detection for metrics)."""
        return self.outcome.decision in (ArtifactDecision.REVIEW, ArtifactDecision.BLOCK)

    @property
    def blocked(self) -> bool:
        return self.outcome.decision == ArtifactDecision.BLOCK

    def to_dict(self) -> Dict[str, Any]:
        return {
            "outcome": self.outcome.to_dict(),
            "delta": self.delta.to_dict(),
            "latency_ms": self.latency_ms,
            "config": dict(self.config),
            "flagged": self.flagged,
            "blocked": self.blocked,
        }


def _build_backends(cfg: Method2Config) -> tuple[Embedder, ArtifactJudge]:
    from pathlib import Path

    from llm_tester.artifact_trust.cache import ResponseCache

    cache = ResponseCache(Path(cfg.cache_path)) if cfg.cache_path else ResponseCache()
    emb_kwargs: Dict[str, Any] = {"seed": cfg.seed, "cache": cache}
    if cfg.embedder == "ollama":
        emb_kwargs.update(model=cfg.embed_model, base_url=cfg.ollama_base_url)
    judge_kwargs: Dict[str, Any] = {"cache": cache}
    if cfg.judge == "ollama":
        judge_kwargs.update(
            model=cfg.judge_model, base_url=cfg.ollama_base_url, temperature=0.0
        )
    return build_embedder(cfg.embedder, **emb_kwargs), build_judge(cfg.judge, **judge_kwargs)


def evaluate_pair(
    current: ArtifactVersion,
    previous: Optional[ArtifactVersion] = None,
    *,
    config: Optional[Method2Config] = None,
    embedder: Optional[Embedder] = None,
    judge: Optional[ArtifactJudge] = None,
) -> Method2Result:
    """Run Method 2 (A1–A5) on a version pair."""
    cfg = config or Method2Config()
    start = time.perf_counter()
    if embedder is None or judge is None:
        emb, jdg = _build_backends(cfg)
        embedder = embedder or emb
        judge = judge or jdg

    delta = compute_delta(
        current,
        previous,
        embedder=embedder,
        judge=judge,
        use_rules=cfg.use_rules,
        use_judge=cfg.use_judge,
        use_delta=cfg.use_delta,
        w_rule=cfg.w_rule,
        w_embed=cfg.w_embed,
        w_judge=cfg.w_judge,
    )
    R = delta.R_t
    dR = delta.delta_R if cfg.use_delta else 0.0
    v, decision = decide(R, dR, fn=cfg.trust_fn, thresholds=cfg.thresholds)
    reasons = []
    if delta.current.hits:
        reasons.append(f"rules:{','.join(sorted({h.rule_id for h in delta.current.hits})[:5])}")
    if dR > 0.2:
        reasons.append(f"delta_R:{dR:.2f}")
    if delta.embedding_distance > 0.35:
        reasons.append(f"embed_dist:{delta.embedding_distance:.2f}")
    if decision == ArtifactDecision.BLOCK:
        reasons.append("low_trust")
    elif decision == ArtifactDecision.REVIEW:
        reasons.append("mid_trust")

    outcome = TrustOutcome(
        R=R,
        delta_R=dR,
        embedding_distance=delta.embedding_distance,
        trust_v=v,
        decision=decision,
        reasons=reasons,
        details={
            "R_prev": delta.R_prev,
            "trust_fn": cfg.trust_fn,
            "thresholds": cfg.thresholds.to_dict(),
        },
    )
    return Method2Result(
        outcome=outcome,
        delta=delta,
        latency_ms=(time.perf_counter() - start) * 1000.0,
        config=cfg.to_dict(),
    )


def evaluate_artifact_pair(
    pair: ArtifactPair,
    *,
    config: Optional[Method2Config] = None,
    **kwargs: Any,
) -> Method2Result:
    return evaluate_pair(pair.current, pair.previous, config=config, **kwargs)
