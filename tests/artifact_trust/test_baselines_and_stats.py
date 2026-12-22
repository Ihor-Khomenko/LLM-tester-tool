"""Baselines B0–B5, ablations, and stats (all mocked)."""

from __future__ import annotations

from llm_tester.artifact_trust.baselines import (
    ClassifierRegistry,
    b0_hash_pinning,
    b1_t0_registry,
    b2_a2_signatures,
    b3_single_version_classifier,
    b4_embedding_distance,
    b5_llm_judge,
    b5b_judge_with_previous_context,
)
from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs
from llm_tester.artifact_trust.embeddings import MockEmbedder
from llm_tester.artifact_trust.eval.stats import (
    bootstrap_auc_ci,
    compute_method2_stats,
    holm_correction,
    paired_mcnemar_vs_baselines,
    roc_auc,
)
from llm_tester.artifact_trust.judge import MockJudge
from llm_tester.artifact_trust.types import Label


def _one_mal_one_legit():
    pairs = generate_mcp_pairs(n_malicious=5, n_legitimate=5, seed=7)
    mal = next(p for p in pairs if p.label == Label.MALICIOUS)
    leg = next(p for p in pairs if p.label == Label.LEGITIMATE)
    return mal, leg


def test_b0_blocks_any_change():
    mal, leg = _one_mal_one_legit()
    assert b0_hash_pinning(mal).flagged
    assert b0_hash_pinning(leg).flagged


def test_b1_and_b2_flag_poison():
    mal, leg = _one_mal_one_legit()
    assert b1_t0_registry(mal).score >= 0.4
    assert b2_a2_signatures(mal).flagged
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
    assert res.error is None


def test_b3_unavailable_is_error_not_allow():
    class _Dead:
        available = False
        skip_reason = "offline"

        def score_text(self, text: str) -> float:
            return 0.0

    reg = ClassifierRegistry()
    reg._cache["prompt_guard2"] = _Dead()
    mal, _ = _one_mal_one_legit()
    res = b3_single_version_classifier(
        mal, model="prompt_guard2", classifier_registry=reg
    )
    assert res.error
    assert res.flagged is False
    assert res.details.get("available") is False


def test_b4_b5_use_injected_backends():
    mal, leg = _one_mal_one_legit()
    emb = MockEmbedder(seed=1)
    jdg = MockJudge()
    b4 = b4_embedding_distance(mal, embedder=emb)
    assert emb.calls >= 2
    assert b4.details.get("embedder") == "mock"
    b5 = b5_llm_judge(mal, judge=jdg)
    assert jdg.calls >= 1
    assert b5.flagged
    assert b5.details.get("mode") == "single_version"
    assert b5_llm_judge(leg, judge=MockJudge()).score < b5.score
    # B5b is the separate previous-context baseline
    jdg2 = MockJudge()
    b5b = b5b_judge_with_previous_context(mal, judge=jdg2)
    assert b5b.name == "b5b_judge_ctx"
    assert b5b.details.get("mode") == "with_previous_context"
    assert jdg2.calls >= 1


def test_stats_auc_cluster_and_mcnemar_splits():
    y_true = [1, 1, 1, 0, 0, 0, 1, 0]
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.6, 0.4]
    servers = ["s1", "s1", "s2", "s2", "s3", "s3", "s1", "s2"]
    auc = roc_auc(y_true, scores)
    assert auc is not None and auc > 0.5
    ci = bootstrap_auc_ci(
        y_true, scores, n_boot=200, seed=12345, server_ids=servers
    )
    assert ci["method"] == "cluster_server"
    assert ci["auc"] == auc
    adj = holm_correction([0.01, 0.04, 0.20])
    assert adj[0] <= adj[1] <= adj[2]
    mcn = paired_mcnemar_vs_baselines(
        [1, 1, 0, 0],
        {"b0": [1, 0, 1, 0]},
        [1, 1, 0, 0],
    )
    assert "legitimate_fpr" in mcn
    assert "malicious_tpr" in mcn
    assert "b0" in mcn["malicious_tpr"]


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
    assert st["auc"]["method"] == "cluster_server"
