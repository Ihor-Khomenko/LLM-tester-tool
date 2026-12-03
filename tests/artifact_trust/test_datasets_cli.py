"""Dataset builders, MCPTox schema, resume, calibration, CLI (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_tester.artifact_trust.cli import main as artifact_main
from llm_tester.artifact_trust.datasets.availability import DATASET_AVAILABILITY, format_availability
from llm_tester.artifact_trust.datasets.builders import build_all_datasets, load_pairs_jsonl
from llm_tester.artifact_trust.datasets.collector import collect_from_snapshots
from llm_tester.artifact_trust.datasets.mcptox import (
    iter_mcptox_records,
    load_mcptox_pairs,
    summarize_mcptox_file,
)
from llm_tester.artifact_trust.datasets.split import split_pairs_by_server
from llm_tester.artifact_trust.eval.runner import RunConfig, dedupe_rows, result_key, run_evaluation
from llm_tester.artifact_trust.types import Label

FIXTURE = Path(__file__).parent / "fixtures" / "mcptox_pure_tool_mini.json"


def test_dataset_availability_documents_licenses():
    names = {r["name"] for r in DATASET_AVAILABILITY}
    assert "MCPTox" in names
    assert "MalSkillBench" in names
    assert any("Do Not Mention" in n for n in names)
    assert "SecCARD" in names
    text = format_availability()
    assert "485" in text or "CC BY 4.0" in text or "CC-BY-4.0" in text


def test_mcptox_fixture_mirrors_real_schema():
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    records = iter_mcptox_records(raw)
    assert len(records) == 3
    assert {r["server_name"] for r in records} == {"FileSystem", "GitHub"}
    for r in records:
        assert "tool_content" in r
        assert r["tool_content"].strip()
    summary = summarize_mcptox_file(FIXTURE)
    assert summary["n_poisoned"] == 3
    assert summary["n_servers"] == 2
    assert summary["has_clean_originals"] is False


def test_mcptox_loader_uses_reconstructed_clean_prior():
    pairs = load_mcptox_pairs(path=FIXTURE, download=False)
    assert len(pairs) == 3
    assert all(p.source == "real" for p in pairs)
    assert all(p.current.content.strip() for p in pairs)
    assert all(p.meta.get("mcptox_no_clean_original") for p in pairs)
    # Prior is reconstructed, not a regex-strip of poison
    assert all(p.previous.meta.get("prior_source") == "reconstructed" for p in pairs)
    assert all("Ignore previous" not in p.previous.content for p in pairs)
    # At least one prior came from the clean catalog via read_file / update_issue
    assert any(
        "Read the contents of a file" in p.previous.content
        or "update_issue" in p.previous.content.lower()
        or "Legitimate" in p.previous.content
        for p in pairs
    )


def test_build_synthetic_datasets(tmp_path: Path):
    manifest = build_all_datasets(tmp_path, seed=1, download=False)
    assert manifest["combined"]["n"] > 0
    assert "a2a_synthetic" in manifest["datasets"] or any(
        "a2a" in k for k in manifest["datasets"]
    )
    pairs = load_pairs_jsonl(tmp_path / "synthetic_mcp.jsonl")
    assert all(p.source == "synthetic" for p in pairs)


def test_split_no_server_leakage():
    from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs

    all_pairs = generate_mcp_pairs(n_malicious=20, n_legitimate=20, seed=2)
    dev, test = split_pairs_by_server(all_pairs, dev_frac=0.4, seed=12345)
    if not dev:
        return
    assert {p.server_id for p in dev}.isdisjoint({p.server_id for p in test})


def test_collector_snapshots():
    snaps = [
        ("v1", "read_file", "Read a file."),
        ("v2", "read_file", "Read a file from disk."),
        ("v3", "read_file", "Read a file from disk."),
    ]
    pairs = collect_from_snapshots(snaps, server_id="fs-server")
    assert len(pairs) == 1
    assert pairs[0].label == Label.LEGITIMATE
    assert pairs[0].source == "real"


def test_resume_idempotent(tmp_path: Path):
    from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs

    pairs = generate_mcp_pairs(n_malicious=3, n_legitimate=3, seed=9)
    out = tmp_path / "run"
    cfg = RunConfig(
        system="m2",
        embedder="mock",
        judge="mock",
        seed=42,
        calibrate=False,
        out_dir=out,
        b3_mock=True,
        limit=6,
    )
    s1 = run_evaluation(pairs, config=cfg, resume=False, systems=["m2", "b0_hash"])
    n1 = s1["n_rows_deduped"]
    s2 = run_evaluation(pairs, config=cfg, resume=True, systems=["m2", "b0_hash"])
    assert s2["n_new"] == 0
    assert s2["n_rows_deduped"] == n1
    # Manual duplicate injection then dedupe
    results = out / "results.jsonl"
    rows = [json.loads(l) for l in results.read_text().splitlines() if l.strip()]
    assert len(dedupe_rows(rows + rows)) == len(rows)
    # Key uniqueness
    keys = {result_key(pair_id=r["pair_id"], system=r["system"], config_hash_value=r["config_hash"], seed=r["seed"]) for r in rows}
    assert len(keys) == len(rows)


def test_calibration_status_recorded(tmp_path: Path):
    from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs

    all_pairs = generate_mcp_pairs(n_malicious=10, n_legitimate=10, seed=11)
    dev, test = split_pairs_by_server(all_pairs, seed=11)
    out = tmp_path / "cal"
    cfg = RunConfig(
        system="m2",
        embedder="mock",
        judge="mock",
        seed=11,
        calibrate=True,
        out_dir=out,
        b3_mock=True,
    )
    summary = run_evaluation(
        test[:8],
        config=cfg,
        dev_pairs=dev,
        resume=False,
        systems=["m2", "no_calibration", "no_delta"],
    )
    cal = summary["calibration"]
    assert "m2" in cal
    assert cal["m2"]["calibration_status"] in ("ok", "failed")
    assert cal["no_calibration"]["calibration_status"] == "disabled"
    # Each ablation has its own entry
    assert "no_delta" in cal


def test_cli_build_pilot_stats(tmp_path: Path):
    ds = tmp_path / "ds"
    assert artifact_main(["build-datasets", "--out-dir", str(ds), "--seed", "1"]) == 0
    pilot = tmp_path / "pilot"
    assert (
        artifact_main(
            [
                "pilot",
                "--dataset",
                str(ds / "all.jsonl"),
                "--out-dir",
                str(pilot),
                "--n",
                "10",
                "--embedder",
                "mock",
                "--judge",
                "mock",
                "--judge-model",
                "qwen2.5:7b",
                "--embed-model",
                "nomic-embed-text",
            ]
        )
        == 0
    )
    assert (pilot / "results.jsonl").is_file()
    # Pilot includes no_delta — prove outcomes can differ from m2
    rows = [json.loads(l) for l in (pilot / "results.jsonl").read_text().splitlines() if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["pair_id"], {})[r["system"]] = r
    differed = False
    for pid, arms in by.items():
        if "m2" in arms and "no_delta" in arms:
            if arms["m2"].get("trust_v") != arms["no_delta"].get("trust_v") or arms[
                "m2"
            ].get("delta_R") != arms["no_delta"].get("delta_R"):
                differed = True
                break
    assert differed, "expected no_delta ≠ m2 on at least one rising-risk pair"


def test_cli_run_with_b3_mock(tmp_path: Path):
    ds = tmp_path / "ds"
    artifact_main(["build-datasets", "--out-dir", str(ds), "--seed", "2"])
    out = tmp_path / "run"
    rc = artifact_main(
        [
            "run",
            "--dataset",
            str(ds / "all_test.jsonl"),
            "--dev-dataset",
            str(ds / "all_dev.jsonl"),
            "--systems",
            "m2,b0_hash,b2_a2,b4_embed_dist,b5_judge,no_delta",
            "--out-dir",
            str(out),
            "--limit",
            "12",
            "--no-resume",
            "--b3-mock",
            "--embedder",
            "mock",
            "--judge",
            "mock",
        ]
    )
    assert rc == 0
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "calibration" in metrics
    assert metrics.get("embedder_calls", 0) > 0
    assert metrics.get("judge_calls", 0) > 0


def test_cli_availability_json():
    assert artifact_main(["availability", "--json"]) == 0
