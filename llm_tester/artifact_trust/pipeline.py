"""Method 2 end-to-end pipeline (A1–A5)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from llm_tester.artifact_trust.a3_risk import DEFAULT_BENIGN_ANCHORS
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
    use_anchors: bool = True
    trust_fn: str = "sum"
    trust_lambda: float = 1.0
    trust_k: float = 1.0
    calibrate_thresholds: bool = True
    thresholds: Thresholds = field(default_factory=Thresholds)
    w_rule: float = 0.45
    w_embed: float = 0.25
    w_judge: float = 0.30
    seed: int = 0
    cache_path: Optional[str] = None
    benign_anchors: Optional[List[str]] = None
    single_version: bool = False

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
            "use_anchors": self.use_anchors,
            "trust_fn": self.trust_fn,
            "trust_lambda": self.trust_lambda,
            "trust_k": self.trust_k,
            "calibrate_thresholds": self.calibrate_thresholds,
            "thresholds": self.thresholds.to_dict(),
            "w_rule": self.w_rule,
            "w_embed": self.w_embed,
            "w_judge": self.w_judge,
            "seed": self.seed,
            "cache_path": self.cache_path,
            "benign_anchors": list(self.benign_anchors)
            if self.benign_anchors is not None
            else None,
            "single_version": self.single_version,
        }

    def with_ablation(self, name: str) -> "Method2Config":
        """Return a copy configured for a named Method-2 ablation / system."""
        cfg = Method2Config(
            **{
                **self.to_dict(),
                "thresholds": Thresholds(**self.thresholds.to_dict()),
            }
        )
        key = (name or "").lower().strip().replace("-", "_")
        if key in ("no_a2", "no_rules"):
            cfg.use_rules = False
        elif key in ("no_judge",):
            cfg.use_judge = False
        elif key in ("no_delta", "no_dr", "no_deltar"):
            cfg.use_delta = False
        elif key in ("no_anchors",):
            cfg.use_anchors = False
        elif key in ("m2_sum", "f_sum", "sum"):
            cfg.trust_fn = "sum"
        elif key in ("m2_lambda", "f_lambda", "lambda"):
            cfg.trust_fn = "lambda"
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
    """Run Method 2 (A1–A5) on a version pair (or single version if previous is None/stub)."""
    cfg = config or Method2Config()
    start = time.perf_counter()
    if embedder is None or judge is None:
        emb, jdg = _build_backends(cfg)
        embedder = embedder or emb
        judge = judge or jdg

    # Single-version mode: ignore prior entirely (MCPTox etc.)
    prev = previous
    use_delta = cfg.use_delta
    if cfg.single_version:
        prev = None
        use_delta = False
    elif previous is not None and previous.meta.get("single_version_stub"):
        prev = None
        use_delta = False

    anchors: Optional[Sequence[str]]
    if not cfg.use_anchors:
        anchors = []
    elif cfg.benign_anchors is not None:
        anchors = list(cfg.benign_anchors)
    else:
        anchors = list(DEFAULT_BENIGN_ANCHORS)

    delta = compute_delta(
        current,
        prev,
        embedder=embedder,
        judge=judge,
        use_rules=cfg.use_rules,
        use_judge=cfg.use_judge,
        use_delta=use_delta,
        w_rule=cfg.w_rule,
        w_embed=cfg.w_embed,
        w_judge=cfg.w_judge,
        reference_corpus=anchors,
        use_anchors=cfg.use_anchors,
    )
    R = delta.R_t
    dR = delta.delta_R if use_delta else 0.0
    v, decision = decide(
        R,
        dR,
        fn=cfg.trust_fn,
        lam=cfg.trust_lambda,
        k=cfg.trust_k,
        thresholds=cfg.thresholds,
    )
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
            "trust_lambda": cfg.trust_lambda,
            "trust_k": cfg.trust_k,
            "use_anchors": cfg.use_anchors,
            "single_version": cfg.single_version or prev is None,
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
    cfg = config or Method2Config()
    # Honour dataset-level single-version flag (MCPTox).
    if (pair.meta or {}).get("eval_mode") == "single_version":
        cfg = Method2Config(
            **{
                **cfg.to_dict(),
                "thresholds": Thresholds(**cfg.thresholds.to_dict()),
                "single_version": True,
                "use_delta": False,
            }
        )
    return evaluate_pair(pair.current, pair.previous, config=cfg, **kwargs)
