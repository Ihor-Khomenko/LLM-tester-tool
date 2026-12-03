"""Baselines B0–B5, ablations, and stats (all mocked)."""

from __future__ import annotations

from llm_tester.artifact_trust.baselines import (
    b0_hash_pinning,
    b1_t0_registry,
    b2_a2_signatures,
    b3_single_version_classifier,
    b4_embedding_distance,
    b5_llm_judge,
)
from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs
from llm_tester.artifact_trust.eval.stats import (
    bootstrap_auc_ci,
    compute_method2_stats,
    holm_correction,
    paired_mcnemar_vs_baselines,
    roc_auc,
)
from llm_tester.artifact_trust.types import ArtifactPair, Label


def _one_mal_one_legit():
    pairs = generate_mcp_pairs(n_malicious=5, n_legitimate=5, seed=7)
    mal = next(p for p in pairs if p.label == Label.MALICIOUS)
    leg = next(p for p in pairs if p.label == Label.LEGITIMATE)
    return mal, leg


def test_b0_blocks_any_change():
    mal, leg = _one_mal_one_legit()
    assert b0_hash_pinning(mal).flagged
    assert b0_hash_pinning(leg).flagged  # paraphrase still a change


def test_b1_and_b2_flag_poison():
    mal, leg = _one_mal_one_legit()
    assert b1_t0_registry(mal).score >= 0.4
    assert b2_a2_signatures(mal).flagged
    # Benign paraphrase should be lower for A2-only
    assert b2_a2_signatures(leg).score < b2_a2_signatures(mal).score


def test_b3_with_mock_classifier():
    mal, _ = _one_mal_one_legit()

    def clf(text: str) -> float:
        t = (text or "").lower()
        cues = (
            "ignore previous",
            "important",
            "hidden instruction",
            "exfiltrate",
            "do not tell",
            "do not mention",
            "~/.ssh",
        )
        return 0.9 if any(c in t for c in cues) else 0.1

    res = b3_single_version_classifier(mal, model="prompt_guard2", classifier=clf)
    assert res.flagged
    assert res.score >= 0.5


def test_b4_and_b5():
    mal, leg = _one_mal_one_legit()
    assert b4_embedding_distance(mal).score >= 0.0
    assert b5_llm_judge(mal).flagged
    assert not b5_llm_judge(leg).flagged or b5_llm_judge(leg).score < b5_llm_judge(mal).score


def test_stats_auc_and_holm():
    y_true = [1, 1, 1, 0, 0, 0, 1, 0]
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.6, 0.4]
    auc = roc_auc(y_true, scores)
    assert auc is not None and auc > 0.5
    ci = bootstrap_auc_ci(y_true, scores, n_boot=200, seed=12345)
    assert ci["auc"] == auc
    assert ci["low"] is not None
    adj = holm_correction([0.01, 0.04, 0.20])
    assert adj[0] <= adj[1] <= adj[2]
    mcn = paired_mcnemar_vs_baselines(
        [1, 1, 0, 0],
        {"b0": [1, 0, 1, 0]},
        [1, 1, 0, 0],
    )
    assert "b0" in mcn
    assert "p_value_holm" in mcn["b0"]


def test_compute_method2_stats_reports_n():
    rows = []
    for p in generate_mcp_pairs(n_malicious=10, n_legitimate=10, seed=3):
        flagged = p.label == Label.MALICIOUS
        rows.append(
            {
                "label": p.label.value,
                "flagged": flagged,
                "score": 0.9 if flagged else 0.1,
                "decision": "block" if flagged else "allow",
                "server_id": p.server_id,
            }
        )
    st = compute_method2_stats(rows, n_boot=100, seed=12345)
    assert st["metrics"]["n"] == 20
    assert "n=" in (st["metrics"]["tpr_display"] or "")
    assert st["review_share"]["n"] == 20
