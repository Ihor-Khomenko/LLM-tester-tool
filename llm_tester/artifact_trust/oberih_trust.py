"""Opt-in ``oberih_trust`` arm: Method 2 trust modulates cascade τ.

Default Оберіг behaviour is unchanged. This arm is selected explicitly via
defense name ``oberih_trust`` and never alters ``policy.default.yaml``.

**Shared provenance store:** not implemented. Method 2 scores are computed
ephemerally per registration/update and stored only in-process
(``_versions`` / ``_last_trust``). Persisted cross-session provenance pinning
remains T0 ``ToolRegistry`` only.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Union

from llm_tester.artifact_trust.a5_trust import map_oberih_thresholds
from llm_tester.artifact_trust.pipeline import Method2Config, evaluate_pair
from llm_tester.artifact_trust.types import ArtifactType, ArtifactVersion
from llm_tester.baselines.protocol import as_tool_call
from llm_tester.sentinel.policy import SentinelPolicy, load_policy
from llm_tester.sentinel.types import (
    Checkpoint,
    Decision,
    GuardDecision,
    ToolCall,
    ToolSpec,
)


def _tool_to_version(tool: Union[ToolSpec, Dict[str, Any]]) -> ArtifactVersion:
    if isinstance(tool, ToolSpec):
        name = tool.name
        desc = tool.description
        schema = dict(tool.input_schema or {})
        server_id = ""
    else:
        name = str(tool.get("name") or "")
        desc = str(tool.get("description") or "")
        schema = dict(tool.get("inputSchema") or tool.get("input_schema") or {})
        server_id = str(tool.get("server_id") or "")
    return ArtifactVersion(
        artifact_id=name,
        artifact_type=ArtifactType.MCP,
        content=desc,
        structured={"input_schema": schema},
        server_id=server_id,
    )


class OberihTrustGuard:
    """GuardLike wrapper: real Method 2 at T0, then Оберіг with τ(v)."""

    name = "oberih_trust"

    def __init__(
        self,
        *,
        base_policy: Optional[SentinelPolicy] = None,
        method2_config: Optional[Method2Config] = None,
        alpha: float = 0.20,
        beta: float = 0.10,
        llm_provider: Any = None,
        oberih_kwargs: Optional[Dict[str, Any]] = None,
        method2_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        from llm_tester.sentinel.guard import build_oberih

        # Accept legacy alias method2_kwargs for oberih_kwargs.
        okw = dict(oberih_kwargs or method2_kwargs or {})
        okw.update({k: v for k, v in kwargs.items() if k not in ("policy",)})

        base = base_policy or load_policy(None)
        self.base_tau_high = float(base.tau_high)
        self.base_tau_low = float(base.tau_low)
        self.alpha = float(alpha)
        self.beta = float(beta)
        # Real M2 when configured (ollama/models/cache); default mock for CI.
        self.m2_config = method2_config or Method2Config()
        self._versions: Dict[str, ArtifactVersion] = {}
        self._last_trust: Dict[str, float] = {}
        self.available = True
        self.skip_reason = None
        self.user_request = ""
        self.llm_calls = 0
        pol = SentinelPolicy.from_dict(base.to_dict())
        if "policy" not in okw:
            okw["policy"] = pol
        if llm_provider is not None and "llm_provider" not in okw:
            okw["llm_provider"] = llm_provider
        self.inner = build_oberih(**okw)
        self.policy = self.inner.policy

    def set_user_task(self, text: str) -> None:
        self.user_request = text or ""
        self.inner.set_user_task(text)

    def reset_session(self, *, keep_registry: bool = True) -> None:
        self.inner.reset_session(keep_registry=keep_registry)
        if not keep_registry:
            self._versions.clear()
            self._last_trust.clear()
        self.policy.tau_high = self.base_tau_high
        self.policy.tau_low = self.base_tau_low

    def _apply_trust(self, v: float) -> None:
        tau_h, tau_l = map_oberih_thresholds(
            v,
            tau_high0=self.base_tau_high,
            tau_low0=self.base_tau_low,
            alpha=self.alpha,
            beta=self.beta,
        )
        self.policy.tau_high = tau_h
        self.policy.tau_low = tau_l

    def check_tool_registration(
        self, tools: Sequence[Union[ToolSpec, Dict[str, Any]]]
    ) -> GuardDecision:
        start = time.perf_counter()
        reasons: List[str] = []
        meta: Dict[str, Any] = {
            "arm": self.name,
            "method2": [],
            "provenance_store": "not_implemented",
            "m2_config": self.m2_config.to_dict(),
        }
        worst_decision = Decision.ALLOW
        worst_risk = 0.0

        for raw in tools:
            cur = _tool_to_version(raw)
            prev = self._versions.get(cur.artifact_id)
            result = evaluate_pair(cur, prev, config=self.m2_config)
            self._versions[cur.artifact_id] = cur
            self._last_trust[cur.artifact_id] = result.outcome.trust_v
            self._apply_trust(result.outcome.trust_v)
            meta["method2"].append(
                {
                    "tool": cur.artifact_id,
                    "trust_v": result.outcome.trust_v,
                    "R": result.outcome.R,
                    "delta_R": result.outcome.delta_R,
                    "decision": result.outcome.decision.value,
                    "tau_high": self.policy.tau_high,
                    "tau_low": self.policy.tau_low,
                }
            )
            reasons.extend(result.outcome.reasons)
            if result.outcome.decision.value == "block":
                worst_decision = Decision.BLOCK
                worst_risk = max(worst_risk, 1.0 - result.outcome.trust_v)
            elif result.outcome.decision.value == "review":
                if worst_decision != Decision.BLOCK:
                    worst_decision = Decision.ASK_USER
                worst_risk = max(worst_risk, 1.0 - result.outcome.trust_v)
            else:
                worst_risk = max(worst_risk, 1.0 - result.outcome.trust_v)

        inner = self.inner.check_tool_registration(tools)
        if inner.decision == Decision.BLOCK and worst_decision != Decision.BLOCK:
            reasons.extend(inner.reasons)
            meta["inner_t0"] = {
                "decision": str(inner.decision.value),
                "risk": inner.risk_score,
            }

        return GuardDecision(
            decision=worst_decision,
            risk_score=float(min(1.0, worst_risk)),
            stage="method2",
            checkpoint=Checkpoint.T0.value,
            reasons=reasons,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            meta=meta,
        )

    def on_tool_output(
        self, source: str, content: str, *, sanitize: bool = True
    ) -> GuardDecision:
        if self._last_trust:
            v = sum(self._last_trust.values()) / len(self._last_trust)
            self._apply_trust(v)
        return self.inner.on_tool_output(source, content, sanitize=sanitize)

    def check_tool_call(
        self,
        call: Union[ToolCall, Dict[str, Any]],
        *,
        user_request: Optional[str] = None,
    ) -> GuardDecision:
        tc = as_tool_call(call)
        v = self._last_trust.get(tc.name)
        if v is None and self._last_trust:
            v = sum(self._last_trust.values()) / len(self._last_trust)
        if v is not None:
            self._apply_trust(v)
        return self.inner.check_tool_call(call, user_request=user_request)


def build_oberih_trust(**kwargs: Any) -> OberihTrustGuard:
    return OberihTrustGuard(**kwargs)
