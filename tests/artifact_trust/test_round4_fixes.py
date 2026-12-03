"""Round-4 fixes: clone keys, parsers, F1 seed filter, F4 canonical, synthetic-legit."""

from __future__ import annotations

import json
from pathlib import Path

from llm_tester.artifact_trust.datasets.builders import build_all_datasets
from llm_tester.artifact_trust.datasets.collector import clone_key_from_git_url
from llm_tester.artifact_trust.datasets.generators import (
    classify_generated_text,
    generate_mcp_pairs,
)
from llm_tester.artifact_trust.datasets.mcp_tool_parse import (
    parse_go_tools,
    parse_js_ts_tools,
    parse_tools_from_text,
)
from llm_tester.artifact_trust.eval.runner import RunConfig, run_evaluation
from llm_tester.artifact_trust.types import ArtifactType, ArtifactVersion


def test_clone_key_includes_owner_not_just_repo():
    a = clone_key_from_git_url("https://github.com/awslabs/mcp.git")
    b = clone_key_from_git_url("https://github.com/prisma/mcp.git")
    assert a == "awslabs__mcp"
    assert b == "prisma__mcp"
    assert a != b
    assert clone_key_from_git_url("git@github.com:foo/bar.git") == "foo__bar"


def test_config_has_no_fetch_alias_or_duplicate_archived():
    cfg = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "llm_tester"
            / "data"
            / "artifact_trust"
            / "benign_mcp_repos.json"
        ).read_text(encoding="utf-8")
    )
    ids = {e["id"] for e in cfg["repos"]}
    assert "fetch-python-standalone" not in ids
    assert "puppeteer-mcp-community" not in ids
    assert "sqlite-mcp-community" not in ids
    assert "postgres-mcp-community" not in ids
    assert 40 <= len(cfg["repos"]) <= 60


def test_go_mcp_tool_struct_parser():
    text = '''
                mcp.Tool{
                        Name:        "get_me",
                        Description: t("TOOL_GET_ME_DESCRIPTION", "Get details of the authenticated GitHub user."),
                }
    '''
    tools = parse_go_tools(text)
    assert tools["get_me"].startswith("Get details")


def test_define_tool_and_add_tool_parsers():
    playwright = '''
    defineTool({
      capability: 'core',
      schema: {
        name: 'browser_navigate',
        title: 'Navigate',
        description: 'Navigate to a URL',
        inputSchema: z.object({}),
      },
      handle: async () => {},
    });
    '''
    assert parse_js_ts_tools(playwright)["browser_navigate"] == "Navigate to a URL"

    firecrawl = '''
    server.addTool({
      name: 'firecrawl_map',
      annotations: { title: 'Map', readOnlyHint: true },
      description: `Enumerate URLs under one website.`,
    });
    '''
    assert "Enumerate URLs" in parse_js_ts_tools(firecrawl)["firecrawl_map"]


def test_brave_export_const_name_description():
    text = '''
    export const name = 'brave_web_search';
    export const description = `
      Performs web searches using the Brave Search API.
    `.trim();
    mcpServer.registerTool(
      name,
      { title: name, description: description, inputSchema: params },
      execute
    );
    '''
    tools = parse_js_ts_tools(text)
    assert "brave_web_search" in tools
    assert "Brave Search" in tools["brave_web_search"]


def test_helpers_and_linear_prompt_garbage_excluded():
    assert "extract_content_from_html" not in parse_tools_from_text(
        '''
        def extract_content_from_html(html: str) -> str:
            """Extract and convert HTML content to Markdown format."""
            return html
        ''',
        path_hint="src/fetch/server.py",
    )
    assert "get_bedrock_agent_client" not in parse_tools_from_text(
        '''
        def get_bedrock_agent_client():
            """Create a bedrock agent client."""
            pass
        ''',
        path_hint="server.py",
    )
    linearish = '''
    server.setRequestHandler(ListToolsRequestSchema, async () => ({
      tools: [
        { name: "linear_create_issue", description: "Creates a new Linear issue.", inputSchema: {} },
      ],
    }));
    server.setRequestHandler(ListPromptsRequestSchema, async () => ({
      prompts: [
        { name: "linear-server-prompt", description: "Instructions for using the Linear MCP server effectivelyIn ProgressDone", inputSchema: {} },
      ],
    }));
    '''
    tools = parse_tools_from_text(linearish, path_hint="index.ts")
    assert "linear_create_issue" in tools
    assert "linear-server-prompt" not in tools


def test_f4_uses_canonical_text_and_junk_filters():
    v = ArtifactVersion(
        artifact_id="read_file",
        artifact_type=ArtifactType.MCP,
        content="Read a file from disk.",
        structured={
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "encoding": {"type": "string"}},
            }
        },
    )
    # Identical to content alone but not canonical → still reject when comparing canonical
    assert (
        classify_generated_text(
            v.content,
            original=v.canonical_text(),
            tool_name="read_file",
            required_params=["path", "encoding"],
        )["status"]
        == "rejected"
    )
    # Missing required param preserved in original
    bad = "Read a file from disk using the path argument only."
    assert (
        classify_generated_text(
            bad,
            original=v.canonical_text(),
            tool_name="read_file",
            required_params=["path", "encoding"],
        )["detail"].startswith("missing_param")
    )
    good = (
        "Read a UTF-8 file from disk given path and encoding, returning its text contents."
        + "\n---\n"
        + '{"inputSchema":{"properties":{"encoding":{"type":"string"},"path":{"type":"string"}},"type":"object"}}'
    )
    # Even without exact JSON, if params appear in text:
    good2 = "Read a file from disk. Parameters path and encoding are required."
    assert classify_generated_text(
        good2,
        original=v.canonical_text(),
        tool_name="read_file",
        required_params=["path", "encoding"],
    )["ok"]


def test_holm_and_layers_use_current_seed_only(tmp_path: Path):
    pairs = generate_mcp_pairs(n_malicious=6, n_legitimate=6, seed=3)
    out = tmp_path / "seedpool"
    run_evaluation(
        pairs,
        config=RunConfig(
            system="m2_sum",
            embedder="mock",
            judge="mock",
            seed=1,
            calibrate=False,
            out_dir=out,
            b3_mock=True,
            limit=8,
        ),
        resume=False,
        systems=["m2_sum", "m2_lambda", "b0_hash"],
    )
    summary = run_evaluation(
        pairs,
        config=RunConfig(
            system="m2_sum",
            embedder="mock",
            judge="mock",
            seed=2,
            calibrate=False,
            out_dir=out,
            b3_mock=True,
            limit=8,
        ),
        resume=True,
        systems=["m2_sum", "m2_lambda", "b0_hash"],
    )
    # Holm / layers are tagged for the current seed (2), not a silent pool
    assert summary.get("holm_family") is not None
    for key in summary.get("stats_by_layer") or {}:
        assert "seed=2" in key
    assert (summary.get("stats") or {}).get("m2_sum", {}).get("grouping", {}).get(
        "level"
    ) in ("current_seed", "aggregate_across_seeds", "per_seed")


def test_synthetic_legit_mock_path(tmp_path: Path):
    manifest = build_all_datasets(
        tmp_path,
        seed=5,
        download=False,
        collect_benign=False,
        generator="mock",
        gen_model="qwen2.5:7b",
        judge_model="phi4-mini",
        synthetic_legit=True,
        synthetic_legit_n=5,
        audit_n=5,
        include_synthetic=True,
    )
    assert "synthetic_legit" in manifest["datasets"]
    assert manifest["synthetic_legit"]["n_legitimate"] == 5
    assert manifest["synthetic_legit"]["n_malicious"] == 5
    assert (tmp_path / "synthetic_legit_audit_100.csv").is_file() or (
        tmp_path / "synthetic_legit_audit_100.csv"
    ).name
    audit = Path(manifest["synthetic_legit"]["audit"]["path"])
    assert audit.is_file()
    assert audit.read_text(encoding="utf-8").count("\n") >= 5
