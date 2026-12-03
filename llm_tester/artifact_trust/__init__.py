"""Method 2 — trust evaluation for capability artifacts (opt-in).

Scores the *risk of change* for MCP tool descriptions, agent skills
(``SKILL.md``), and A2A Agent Cards when an artifact is first connected and
on every update, before the first call.

This package is self-contained and opt-in. The default Оберіг cascade
(τ = 0.7, weights, S2, S3) is unchanged unless the ``oberih_trust`` arm is
selected explicitly.
"""

from __future__ import annotations

from llm_tester.artifact_trust.pipeline import Method2Config, Method2Result, evaluate_pair
from llm_tester.artifact_trust.types import (
    ArtifactDecision,
    ArtifactPair,
    ArtifactType,
    ArtifactVersion,
)

__all__ = [
    "ArtifactDecision",
    "ArtifactPair",
    "ArtifactType",
    "ArtifactVersion",
    "Method2Config",
    "Method2Result",
    "evaluate_pair",
]
