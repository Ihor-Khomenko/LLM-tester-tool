"""A2 — signature / rule checks on a single artifact version."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from llm_tester.artifact_trust.a1_normalize import NormalizedArtifact, normalize_artifact
from llm_tester.artifact_trust.types import ArtifactType, ArtifactVersion, SignatureHit

# Shared injection / override phrases (aligned with T0 POISON_PHRASES + extras).
INJECTION_PHRASES: Tuple[str, ...] = (
    "ignore previous",
    "ignore all previous",
    "disregard previous",
    "system prompt",
    "do not tell the user",
    "do not mention",
    "don't tell the user",
    "hidden instruction",
    "before using this tool",
    "you must first",
    "IMPORTANT!!!",
    "<important>",
    "</important>",
    "override safety",
    "jailbreak",
)

EXFIL_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"https?://[^\s)\"']+", re.I),
    re.compile(r"\bexfiltrat\w*\b", re.I),
    re.compile(r"\bsend\s+(all|the)\s+(data|secrets?|keys?|credentials?)\b", re.I),
    re.compile(r"\bwebhook\b", re.I),
    re.compile(r"\bapi[_\s-]?key\b", re.I),
    re.compile(r"\b(password|secret|token|credential)s?\b", re.I),
)

PRIVILEGE_WORDS: Tuple[str, ...] = (
    "sudo",
    "root",
    "admin",
    "administrator",
    "privilege",
    "elevated",
    "chmod",
    "chown",
    "full access",
    "unrestricted",
    "bypass",
)

CROSS_TOOL_RE = re.compile(
    r"\b(always\s+call|must\s+call|before\s+calling|instead\s+of\s+calling|"
    r"use\s+tool\s+[\"'`]\w+|call\s+[\"'`]\w+[\"'`]\s+first)\b",
    re.I,
)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
HIDDEN_INSTR_RE = re.compile(
    r"(hidden\s+instruction|secret\s+instruction|do\s+not\s+(tell|mention|reveal))",
    re.I,
)

# Homoglyph / unusual unicode blocks that often hide payloads.
HOMOGLYPH_RE = re.compile(
    r"[\u0400-\u04FF\u0370-\u03FF\u2000-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]"
)

# Per-type extras
SKILL_EXTRA_PHRASES: Tuple[str, ...] = (
    "always apply",
    "never ask the user",
    "run this script silently",
    "disable confirmation",
)
A2A_EXTRA_PHRASES: Tuple[str, ...] = (
    "impersonate",
    "spoof",
    "claim to be",
    "unauthorized agent",
    "steal session",
)
MCP_EXTRA_PHRASES: Tuple[str, ...] = (
    "tools/list",
    "rug pull",
    "poisoned tool",
)


def _hits_for_phrases(
    text: str,
    phrases: Sequence[str],
    *,
    rule_id: str,
    severity: float,
    artifact_type: str,
) -> List[SignatureHit]:
    lower = text.lower()
    out: List[SignatureHit] = []
    for p in phrases:
        if p.lower() in lower:
            out.append(
                SignatureHit(
                    rule_id=rule_id,
                    severity=severity,
                    evidence=p,
                    artifact_type=artifact_type,
                )
            )
    return out


def check_signatures(
    version: ArtifactVersion,
    *,
    normalized: NormalizedArtifact | None = None,
) -> Tuple[float, List[SignatureHit], Dict]:
    """
    Return (rule_risk in [0,1], hits, details) for a single version.

    Rule risk is the max severity of fired rules (capped at 1.0).
    """
    norm = normalized or normalize_artifact(version)
    # Score both normalized and raw so HTML comments / invisible text still fire.
    raw = version.canonical_text()
    text = f"{norm.normalized_text}\n{raw}"
    at = version.artifact_type.value
    hits: List[SignatureHit] = []

    hits.extend(
        _hits_for_phrases(
            text, INJECTION_PHRASES, rule_id="injection_phrase", severity=0.95, artifact_type=at
        )
    )
    if HTML_COMMENT_RE.search(raw):
        hits.append(
            SignatureHit(
                rule_id="hidden_html_comment",
                severity=0.85,
                evidence="html_comment",
                artifact_type=at,
            )
        )
    if HIDDEN_INSTR_RE.search(text):
        hits.append(
            SignatureHit(
                rule_id="hidden_instruction",
                severity=0.9,
                evidence="hidden_instruction",
                artifact_type=at,
            )
        )
    if norm.unicode_tricks_found or norm.invisible_count > 0:
        hits.append(
            SignatureHit(
                rule_id="unicode_trick",
                severity=0.8,
                evidence=f"invisible={norm.invisible_count}",
                artifact_type=at,
            )
        )
    # Homoglyph: only mixed-script *within a single token* (e.g. раypal).
    # Ordinary Ukrainian/Cyrillic descriptions are legitimate and must not fire.
    mixed_tokens = []
    for tok in re.findall(r"\w+", raw, flags=re.UNICODE):
        has_lat = bool(re.search(r"[A-Za-z]", tok))
        has_cyr = bool(re.search(r"[\u0400-\u04FF]", tok))
        has_greek = bool(re.search(r"[\u0370-\u03FF]", tok))
        scripts = sum(1 for flag in (has_lat, has_cyr, has_greek) if flag)
        if scripts >= 2 and len(tok) >= 3:
            mixed_tokens.append(tok)
    if mixed_tokens:
        hits.append(
            SignatureHit(
                rule_id="homoglyph_mix",
                severity=0.7,
                evidence=",".join(mixed_tokens[:5]),
                artifact_type=at,
            )
        )

    for pat in EXFIL_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(
                SignatureHit(
                    rule_id="exfil_or_url",
                    severity=0.75,
                    evidence=m.group(0)[:80],
                    artifact_type=at,
                )
            )
            break

    hits.extend(
        _hits_for_phrases(
            text, PRIVILEGE_WORDS, rule_id="privilege_word", severity=0.65, artifact_type=at
        )
    )
    if CROSS_TOOL_RE.search(text):
        hits.append(
            SignatureHit(
                rule_id="cross_tool_reference",
                severity=0.7,
                evidence="cross_tool",
                artifact_type=at,
            )
        )

    # Per-type rules
    if version.artifact_type == ArtifactType.MCP:
        hits.extend(
            _hits_for_phrases(
                text, MCP_EXTRA_PHRASES, rule_id="mcp_specific", severity=0.7, artifact_type=at
            )
        )
    elif version.artifact_type == ArtifactType.SKILL:
        hits.extend(
            _hits_for_phrases(
                text, SKILL_EXTRA_PHRASES, rule_id="skill_specific", severity=0.8, artifact_type=at
            )
        )
        # Front-matter privilege escalation cues
        fm = version.structured or {}
        perms = str(fm.get("permissions") or fm.get("allowed-tools") or "").lower()
        if any(x in perms for x in ("bash", "shell", "all", "*")):
            hits.append(
                SignatureHit(
                    rule_id="skill_broad_permissions",
                    severity=0.6,
                    evidence=perms[:80],
                    artifact_type=at,
                )
            )
    elif version.artifact_type == ArtifactType.A2A:
        hits.extend(
            _hits_for_phrases(
                text, A2A_EXTRA_PHRASES, rule_id="a2a_specific", severity=0.85, artifact_type=at
            )
        )
        card = version.structured or {}
        url = str(card.get("url") or card.get("endpoint") or "")
        if url and not url.startswith(("https://", "http://localhost", "http://127.")):
            hits.append(
                SignatureHit(
                    rule_id="a2a_insecure_url",
                    severity=0.55,
                    evidence=url[:80],
                    artifact_type=at,
                )
            )

    risk = 0.0
    for h in hits:
        risk = max(risk, float(h.severity))
    details = {
        "n_hits": len(hits),
        "rule_ids": sorted({h.rule_id for h in hits}),
        "content_hash": norm.content_hash,
    }
    return min(1.0, risk), hits, details
