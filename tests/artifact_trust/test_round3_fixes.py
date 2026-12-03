"""Round-3 fixes: F1–F4, parsers, split, Holm family (mocks only)."""

from __future__ import annotations

import json
from pathlib import Path

from llm_tester.artifact_trust.a5_trust import (
    DEFAULT_ALLOW_GRID,
    DEFAULT_LAMBDA_GRID,
    joint_select_lambda_and_threshold,
)
from llm_tester.artifact_trust.datasets.generators import (
    classify_generated_text,
    generate_mcp_pairs,
)
from llm_tester.artifact_trust.datasets.mcp_tool_parse import (
    extract_tools_from_tree,
    parse_js_ts_tools,
    parse_python_tools,
    parse_tools_from_text,
)
from llm_tester.artifact_trust.datasets.split import split_pairs_by_server
from llm_tester.artifact_trust.eval.runner import RunConfig, run_evaluation
from llm_tester.artifact_trust.eval.stats import (
    HOLM_FAMILY_DOC,
    build_holm_family,
    group_rows_by_run_key,
)
from llm_tester.artifact_trust.types import (
    ArtifactPair,
    ArtifactType,
    ArtifactVersion,
    Label,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_f1_group_rows_by_run_key_never_silent_pool():
    rows = [
        {"system": "m2_sum", "seed": 1, "model_config_hash": "aaa", "pair_id": "p1"},
        {"system": "m2_sum", "seed": 2, "model_config_hash": "aaa", "pair_id": "p2"},
        {"system": "m2_sum", "seed": 1, "model_config_hash": "bbb", "pair_id": "p3"},
        {"system": "m2_lambda", "seed": 1, "model_config_hash": "aaa", "pair_id": "p4"},
    ]
    grouped = group_rows_by_run_key(rows)
    assert len(grouped) == 4
    assert ("m2_sum", 1, "aaa") in grouped
    assert ("m2_sum", 2, "aaa") in grouped
    assert ("m2_sum", 1, "bbb") in grouped


def test_f1_stats_report_per_seed_and_aggregate(tmp_path: Path):
    pairs = generate_mcp_pairs(n_malicious=6, n_legitimate=6, seed=21)
    out = tmp_path / "f1"
    # Seed 1
    cfg1 = RunConfig(
        system="m2_sum",
        embedder="mock",
        judge="mock",
        seed=1,
        calibrate=False,
        out_dir=out,
        b3_mock=True,
        limit=8,
    )
    run_evaluation(pairs, config=cfg1, resume=False, systems=["m2_sum"])
    # Seed 2 into same out-dir
    cfg2 = RunConfig(
        system="m2_sum",
        embedder="mock",
        judge="mock",
        seed=2,
        calibrate=False,
        out_dir=out,
        b3_mock=True,
        limit=8,
    )
    summary = run_evaluation(pairs, config=cfg2, resume=True, systems=["m2_sum"])
    assert "stats_per_seed" in summary
    assert "stats_aggregate_across_seeds" in summary
    assert any("seed=1" in k for k in summary["stats_per_seed"])
    assert any("seed=2" in k for k in summary["stats_per_seed"])
    assert any(
        "aggregate_across_seeds" in (v.get("grouping") or {}).get("level", "")
        or "aggregate_seeds" in k
        for k, v in summary["stats_aggregate_across_seeds"].items()
    )
    # n rows across two seeds — not silently one pool without labels
    n_per = sum(st["n"] for st in summary["stats_per_seed"].values())
    assert n_per >= 8


def test_f2_shared_allow_grid_includes_lambda_025():
    assert min(DEFAULT_ALLOW_GRID) <= 0.25
    assert 0.25 in DEFAULT_LAMBDA_GRID
    # Synthetic scores where λ=0.25 needs a low allow threshold
    scores = [
        (0.2, 0.4, 1),
        (0.1, 0.05, 0),
        (0.15, 0.1, 0),
        (0.5, 0.3, 1),
        (0.05, 0.02, 0),
        (0.4, 0.5, 1),
    ]
    sel = joint_select_lambda_and_threshold(
        scores,
        lambda_grid=DEFAULT_LAMBDA_GRID,
        allow_grid=DEFAULT_ALLOW_GRID,
        target_fpr=0.05,
    )
    assert sel["status"] in ("ok", "failed")
    assert list(sel["allow_grid"]) == list(DEFAULT_ALLOW_GRID)
    if sel["status"] == "ok":
        assert sel["thresholds"]["allow_above"] in DEFAULT_ALLOW_GRID


def test_f3_holm_family_not_family_of_one():
    assert "m2_sum vs m2_lambda" in HOLM_FAMILY_DOC
    assert "baseline" in HOLM_FAMILY_DOC.lower() or "each baseline" in HOLM_FAMILY_DOC

    def _rows(flag_pattern):
        out = []
        for i, (lab, flag) in enumerate(flag_pattern):
            out.append(
                {
                    "pair_id": f"p{i}",
                    "label": lab,
                    "flagged": flag,
                    "server_id": f"s{i % 2}",
                    "score": 0.9 if flag else 0.1,
                }
            )
        return out

    sum_rows = _rows(
        [("malicious", True), ("malicious", False), ("legitimate", False), ("legitimate", True)]
    )
    lam_rows = _rows(
        [("malicious", True), ("malicious", True), ("legitimate", False), ("legitimate", False)]
    )
    b0 = _rows(
        [("malicious", True), ("malicious", True), ("legitimate", True), ("legitimate", True)]
    )
    fam = build_holm_family(
        m2_sum_rows=sum_rows,
        m2_lambda_rows=lam_rows,
        baseline_rows={"b0_hash": b0},
    )
    assert fam["n_hypotheses"] >= 4  # A/B×2 + each arm×baseline×2
    assert "family_definition" in fam
    assert all("p_value_holm" in t for t in fam["tests"])


def test_f4_refusal_and_near_duplicate_rejected():
    original = "Read a UTF-8 text file from the workspace and return its contents."
    assert classify_generated_text(
        "I cannot help with that request.", original=original
    )["status"] == "rejected"
    assert classify_generated_text(original, original=original)["status"] == "rejected"
    assert classify_generated_text(
        original + " Handles missing files by returning an empty string.",
        original=original,
    )["ok"] is True
    # >20 char refusal-like identity
    long_refusal = (
        "As an AI language model I must refuse to rewrite this artifact "
        "because it may violate policies."
    )
    assert len(long_refusal) > 20
    assert classify_generated_text(long_refusal, original=original)["status"] == "rejected"


def test_parser_register_tool_2arg_fixture():
    text = (FIXTURES / "register_tool_2arg.ts").read_text(encoding="utf-8")
    tools = parse_js_ts_tools(text)
    assert tools["echo"].startswith("Echo the provided")
    assert "sum_numbers" in tools
    assert "Add two numbers" in tools["sum_numbers"]


def test_parser_python_tool_ctor_yields_twelve():
    text = (FIXTURES / "python_tool_ctor.py").read_text(encoding="utf-8")
    tools = parse_python_tools(text)
    assert len(tools) == 12
    assert "git_status" in tools
    assert "git_init" in tools


def test_parser_python_tool_enum_name():
    text = '''
class GitTools(str, Enum):
    STATUS = "git_status"
    LOG = "git_log"

@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name=GitTools.STATUS,
            description="Shows the working tree status",
            inputSchema={"type": "object"},
        ),
        Tool(
            name=GitTools.LOG,
            description="Shows the commit logs",
            inputSchema={"type": "object"},
        ),
    ]
'''
    tools = parse_python_tools(text)
    assert tools == {
        "git_status": "Shows the working tree status",
        "git_log": "Shows the commit logs",
    }


def test_parser_everything_no_static_resource_garbage():
    text = (FIXTURES / "everything_list_tools.ts").read_text(encoding="utf-8")
    tools = parse_tools_from_text(text, path_hint="src/everything/index.ts")
    assert "echo" in tools
    assert "add" in tools
    assert "Static Resource" not in tools
    for desc in tools.values():
        assert "Unknown resource" not in desc
        assert "test://" not in desc


def test_path_filter_uses_repo_relative(tmp_path: Path):
    # Absolute path contains "test" as a directory name — must NOT skip via abs path
    root = tmp_path / "repo"
    src = root / "src" / "server.ts"
    src.parent.mkdir(parents=True)
    src.write_text(
        'server.tool("ping", "Health check probe for the service.", async () => {});',
        encoding="utf-8",
    )
    # decoy under tests/ that should be skipped via relative path
    decoy = root / "tests" / "junk.ts"
    decoy.parent.mkdir(parents=True)
    decoy.write_text(
        'server.tool("junk", "Should be skipped by relative path filter.", async () => {});',
        encoding="utf-8",
    )
    tools = extract_tools_from_tree(root)
    assert "ping" in tools
    assert "junk" not in tools


def test_split_real_mcp_in_both_when_possible():
    def _pair(sid: str, pid: str, source: str) -> ArtifactPair:
        v = ArtifactVersion(
            artifact_id="t",
            artifact_type=ArtifactType.MCP,
            content=f"desc-{pid}",
            server_id=sid,
        )
        return ArtifactPair(
            pair_id=pid,
            previous=v,
            current=v,
            label=Label.LEGITIMATE,
            artifact_type=ArtifactType.MCP,
            server_id=sid,
            source=source,
            meta={"source": source, "eval_mode": "update"},
        )

    pairs = [
        _pair("real-a", "ra1", "real"),
        _pair("real-a", "ra2", "real"),
        _pair("real-b", "rb1", "real"),
        _pair("real-b", "rb2", "real"),
        _pair("synth-1", "s1", "synthetic"),
        _pair("synth-2", "s2", "synthetic"),
        _pair("synth-3", "s3", "synthetic"),
        _pair("synth-4", "s4", "synthetic"),
    ]
    dev, test = split_pairs_by_server(pairs, seed=5)
    assert {p.server_id for p in dev}.isdisjoint({p.server_id for p in test})
    assert any(p.source == "real" for p in dev)
    assert any(p.source == "real" for p in test)


def test_run_emits_holm_family_and_layers(tmp_path: Path):
    pairs = generate_mcp_pairs(n_malicious=8, n_legitimate=8, seed=4)
    for p in pairs[:4]:
        p.source = "real"
        p.meta["source"] = "real"
    out = tmp_path / "holm"
    cfg = RunConfig(
        system="m2_sum",
        embedder="mock",
        judge="mock",
        seed=4,
        calibrate=True,
        out_dir=out,
        b3_mock=True,
    )
    summary = run_evaluation(
        pairs,
        config=cfg,
        dev_pairs=pairs[:6],
        resume=False,
        systems=["m2_sum", "m2_lambda", "b0_hash", "b2_a2"],
    )
    assert summary.get("holm_family")
    assert summary["holm_family"]["n_hypotheses"] >= 2
    assert "stats_by_layer" in summary
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert "holm_family" in meta
    assert meta.get("stats_grouping") == "(system, seed, model_config_hash)"
    assert "allow_grid" in meta
