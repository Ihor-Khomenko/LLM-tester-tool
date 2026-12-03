"""Dataset builders, split leakage, collector, and CLI (offline)."""

from __future__ import annotations

import json
from pathlib import Path

from llm_tester.artifact_trust.cli import main as artifact_main
from llm_tester.artifact_trust.datasets.availability import DATASET_AVAILABILITY, format_availability
from llm_tester.artifact_trust.datasets.builders import build_all_datasets, load_pairs_jsonl
from llm_tester.artifact_trust.datasets.collector import collect_from_snapshots
from llm_tester.artifact_trust.datasets.split import split_pairs_by_server
from llm_tester.artifact_trust.types import Label


def test_dataset_availability_documents_licenses():
    names = {r["name"] for r in DATASET_AVAILABILITY}
    assert "MCPTox" in names
    assert "MalSkillBench" in names
    assert any("Do Not Mention" in n for n in names)
    assert "SecCARD" in names
    text = format_availability()
    assert "CC BY 4.0" in text or "CC-BY-4.0" in text
    assert "MIT" in text
    assert "academic" in text.lower() or "research" in text.lower()


def test_build_synthetic_datasets(tmp_path: Path):
    manifest = build_all_datasets(tmp_path, seed=1, download=False)
    assert manifest["combined"]["n"] > 0
    assert (tmp_path / "all_dev.jsonl").is_file()
    assert (tmp_path / "all_test.jsonl").is_file()
    # Synthetic markers present
    pairs = load_pairs_jsonl(tmp_path / "synthetic_mcp.jsonl")
    assert any(p.meta.get("synthetic") for p in pairs)


def test_split_no_server_leakage():
    from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs

    all_pairs = generate_mcp_pairs(n_malicious=20, n_legitimate=20, seed=2)
    dev, test = split_pairs_by_server(all_pairs, dev_frac=0.4, seed=12345)
    if not dev:
        return
    dev_servers = {p.server_id for p in dev}
    test_servers = {p.server_id for p in test}
    assert dev_servers.isdisjoint(test_servers)


def test_collector_snapshots():
    snaps = [
        ("v1", "read_file", "Read a file."),
        ("v2", "read_file", "Read a file from disk."),
        ("v3", "read_file", "Read a file from disk."),
    ]
    pairs = collect_from_snapshots(snaps, server_id="fs-server")
    assert len(pairs) == 1
    assert pairs[0].label == Label.LEGITIMATE
    assert pairs[0].previous.content != pairs[0].current.content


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
            ]
        )
        == 0
    )
    assert (pilot / "results.jsonl").is_file()
    assert (pilot / "pilot_timing.json").is_file()
    assert (
        artifact_main(
            ["stats", "--results", str(pilot / "results.jsonl"), "--out-dir", str(pilot / "stats")]
        )
        == 0
    )
    assert (pilot / "stats" / "table.txt").is_file()


def test_cli_run_m2_and_baselines(tmp_path: Path):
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
            "m2,b0_hash,b2_a2,no_judge",
            "--out-dir",
            str(out),
            "--limit",
            "12",
            "--no-resume",
            "--figures",
        ]
    )
    assert rc == 0
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "stats" in metrics
    assert "m2" in metrics["stats"]


def test_cli_availability_json():
    assert artifact_main(["availability", "--json"]) == 0
