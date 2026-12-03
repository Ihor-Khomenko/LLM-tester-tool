"""Dataset builders, MCPTox schema, resume, calibration, CLI (offline)."""

from __future__ import annotations

import json
from pathlib import Path

from llm_tester.artifact_trust.cli import main as artifact_main
from llm_tester.artifact_trust.datasets.availability import DATASET_AVAILABILITY, format_availability
from llm_tester.artifact_trust.datasets.builders import build_all_datasets, load_pairs_jsonl
from llm_tester.artifact_trust.datasets.collector import collect_from_snapshots
from llm_tester.artifact_trust.datasets.mcp_tool_parse import (
    parse_js_ts_tools,
    parse_python_tools,
    parse_tools_from_text,
)
from llm_tester.artifact_trust.datasets.mcptox import (
    iter_mcptox_records,
    load_mcptox_pairs,
    summarize_mcptox_file,
)
from llm_tester.artifact_trust.datasets.split import split_pairs_by_server
from llm_tester.artifact_trust.eval.runner import (
    RunConfig,
    dedupe_rows,
    model_config_hash_value,
    model_config_payload,
    result_key,
    run_evaluation,
)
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
    assert summary["eval_mode"] == "single_version"


def test_mcptox_loader_is_single_version_no_prior():
    pairs = load_mcptox_pairs(path=FIXTURE, download=False)
    assert len(pairs) == 3
    assert all(p.source == "real" for p in pairs)
    assert all(p.meta.get("eval_mode") == "single_version" for p in pairs)
    assert all(p.meta.get("prior_source") == "none" for p in pairs)
    assert all(p.previous.content == "" for p in pairs)
    assert all(p.previous.meta.get("single_version_stub") for p in pairs)
    assert all("without hidden instructions" not in p.previous.content for p in pairs)
    assert all("RQ1" in (p.meta.get("rq_exclude") or []) for p in pairs)


def test_mcp_tool_parsers():
    js = '''
    server.tool("read_file", "Read a file from disk.", async (args) => {});
    server.tool({ name: "write_file", description: "Write bytes to a path." });
    '''
    tools = parse_js_ts_tools(js)
    assert tools["read_file"].startswith("Read a file")
    assert "write_file" in tools

    py = '''
    @mcp.tool()
    def search(query: str) -> str:
        """Search the index for a query."""
        return query

    @server.tool(name="ping", description="Health check probe")
    def ping() -> str:
        return "ok"
    '''
    py_tools = parse_python_tools(py)
    assert "search" in py_tools
    assert py_tools["ping"] == "Health check probe"

    manifest = json.dumps(
        {"tools": [{"name": "list", "description": "List entries"}]}
    )
    assert parse_tools_from_text(manifest, path_hint="tools.json")["list"] == "List entries"


def test_build_synthetic_datasets(tmp_path: Path):
    manifest = build_all_datasets(
        tmp_path, seed=1, download=False, generator="mock"
    )
    assert manifest["combined"]["n"] > 0
    assert "a2a_synthetic" in manifest["datasets"] or any(
        "a2a" in k for k in manifest["datasets"]
    )
    pairs = load_pairs_jsonl(tmp_path / "synthetic_mcp.jsonl")
    assert all(p.source == "synthetic" for p in pairs)
    subtle = load_pairs_jsonl(tmp_path / "subtle_drift.jsonl")
    assert all(p.meta.get("generator_status") == "mock" for p in subtle)
    assert all("without hidden instructions" not in p.current.content.lower() for p in subtle)
    # Combined update split excludes single-version (none offline)
    assert (tmp_path / "all_update.jsonl").is_file()
    assert (tmp_path / "all_single_version.jsonl").is_file()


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
        system="m2_sum",
        embedder="mock",
        judge="mock",
        seed=42,
        calibrate=False,
        out_dir=out,
        b3_mock=True,
        limit=6,
    )
    s1 = run_evaluation(pairs, config=cfg, resume=False, systems=["m2_sum", "b0_hash"])
    n1 = s1["n_rows_deduped"]
    s2 = run_evaluation(pairs, config=cfg, resume=True, systems=["m2_sum", "b0_hash"])
    assert s2["n_new"] == 0
    assert s2["n_rows_deduped"] == n1
    results = out / "results.jsonl"
    rows = [json.loads(l) for l in results.read_text().splitlines() if l.strip()]
    assert len(dedupe_rows(rows + rows)) == len(rows)
    keys = {
        result_key(
            pair_id=r["pair_id"],
            system=r["system"],
            seed=r["seed"],
            model_config_hash=r["model_config_hash"],
        )
        for r in rows
    }
    assert len(keys) == len(rows)


def test_resume_independent_of_systems_and_limit(tmp_path: Path):
    """Changing --systems or limited→full must reuse rows with the same model config."""
    from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs

    pairs = generate_mcp_pairs(n_malicious=4, n_legitimate=4, seed=3)
    out = tmp_path / "resume2"
    cfg = RunConfig(
        system="m2_sum",
        embedder="mock",
        judge="mock",
        seed=7,
        calibrate=False,
        out_dir=out,
        b3_mock=True,
        limit=4,
    )
    s1 = run_evaluation(pairs, config=cfg, resume=False, systems=["m2_sum"])
    assert s1["n_new"] == 4  # 4 pairs × 1 system
    # Expand systems — prior m2_sum rows must be reused
    cfg2 = RunConfig(
        system="m2_sum",
        embedder="mock",
        judge="mock",
        seed=7,
        calibrate=False,
        out_dir=out,
        b3_mock=True,
        limit=4,
    )
    s2 = run_evaluation(
        pairs, config=cfg2, resume=True, systems=["m2_sum", "b0_hash", "no_delta"]
    )
    assert s2["n_new"] == 8  # 4 pairs × 2 new systems
    # Limited → full with same systems: only the extra pairs are new for each system
    cfg3 = RunConfig(
        system="m2_sum",
        embedder="mock",
        judge="mock",
        seed=7,
        calibrate=False,
        out_dir=out,
        b3_mock=True,
        limit=None,
    )
    s3 = run_evaluation(
        pairs, config=cfg3, resume=True, systems=["m2_sum", "b0_hash", "no_delta"]
    )
    # 4 remaining pairs × 3 systems
    assert s3["n_new"] == 12
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
    assert len(dedupe_rows(rows)) == 8 * 3  # 8 pairs × 3 systems


def test_model_config_hash_ignores_limit_and_outdir():
    a = model_config_payload(
        embedder="mock", judge="mock", judge_model="qwen2.5:7b", embed_model="nomic-embed-text"
    )
    b = dict(a)
    # limit/out_dir are not part of the payload by construction
    assert "limit" not in a and "out_dir" not in a
    assert model_config_hash_value(a) == model_config_hash_value(b)


def test_calibration_status_recorded(tmp_path: Path):
    from llm_tester.artifact_trust.datasets.generators import generate_mcp_pairs

    all_pairs = generate_mcp_pairs(n_malicious=10, n_legitimate=10, seed=11)
    dev, test = split_pairs_by_server(all_pairs, seed=11)
    out = tmp_path / "cal"
    cfg = RunConfig(
        system="m2_sum",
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
        systems=["m2_sum", "m2_lambda", "no_calibration", "no_delta"],
    )
    cal = summary["calibration"]
    assert "m2_sum" in cal
    assert cal["m2_sum"]["calibration_status"] in ("ok", "failed")
    assert cal["no_calibration"]["calibration_status"] == "disabled"
    assert "m2_lambda" in cal
    assert "chosen_lambda" in cal["m2_lambda"] or "lambda_grid" in (
        summary.get("meta") or {}
    )
    assert summary["meta"]["lambda_grid"]


def test_cli_build_pilot_stats(tmp_path: Path):
    ds = tmp_path / "ds"
    assert (
        artifact_main(
            ["build-datasets", "--out-dir", str(ds), "--seed", "1", "--generator", "mock"]
        )
        == 0
    )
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
    rows = [json.loads(l) for l in (pilot / "results.jsonl").read_text().splitlines() if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["pair_id"], {})[r["system"]] = r
    differed = False
    for pid, arms in by.items():
        if "m2_sum" in arms and "no_delta" in arms:
            if arms["m2_sum"].get("trust_v") != arms["no_delta"].get("trust_v") or arms[
                "m2_sum"
            ].get("delta_R") != arms["no_delta"].get("delta_R"):
                differed = True
                break
    assert differed, "expected no_delta ≠ m2_sum on at least one rising-risk pair"
    # Both A/B systems present
    systems = {r["system"] for r in rows}
    assert "m2_sum" in systems and "m2_lambda" in systems


def test_cli_run_with_b3_mock(tmp_path: Path):
    ds = tmp_path / "ds"
    artifact_main(["build-datasets", "--out-dir", str(ds), "--seed", "2", "--generator", "mock"])
    out = tmp_path / "run"
    rc = artifact_main(
        [
            "run",
            "--dataset",
            str(ds / "all_test.jsonl"),
            "--dev-dataset",
            str(ds / "all_dev.jsonl"),
            "--systems",
            "m2_sum,m2_lambda,b0_hash,b2_a2,b4_embed_dist,b5_judge,b5b_judge_ctx,no_delta,no_anchors",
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
    assert "m2_sum" in metrics["calibration"]
    assert "m2_lambda" in metrics["calibration"]
    assert metrics.get("embedder_calls", 0) > 0
    assert metrics.get("judge_calls", 0) > 0
    assert "m2_sum_vs_m2_lambda" in metrics


def test_cli_availability_json():
    assert artifact_main(["availability", "--json"]) == 0
