"""Parse MCP tool name/description pairs from server source and manifests.

Supports:
- JSON tool manifests / OpenAPI operation summaries
- TS/JS ``server.tool``, ``registerTool``, ``addTool``, ``defineTool({schema})``
- Exported ``const name`` + ``const description`` (Brave-style)
- ``ListToolsRequestSchema`` ``{ name, description }`` objects (concat-safe)
- Python ``@mcp.tool``, ``Tool(name=..., description=...)``
- Go ``mcp.NewTool`` / ``mcp.Tool{Name, Description}`` (+ ``t(key, default)``)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# --- JS / TS -----------------------------------------------------------------

# server.tool("name", "description", ...)
_JS_TOOL_CALL_RE = re.compile(
    r"""(?:server|mcp)\.(?:tool|registerTool)\s*\(\s*['"`]([^'"`]+)['"`]\s*,\s*['"`]([^'"`]+)['"`]""",
    re.M,
)

# registerTool("name", { ... description: "..." ... }, handler)  — 2025.11+
_JS_REGISTER_TOOL_2ARG_RE = re.compile(
    r"""(?:server|mcp)\.registerTool\s*\(\s*['"`]([^'"`]+)['"`]\s*,\s*\{([\s\S]*?)\}\s*,""",
    re.M,
)

_JS_TOOL_OBJECT_RE = re.compile(
    r"""(?:server|mcp)\.(?:tool|registerTool)\s*\(\s*\{([^}]{0,4000})\}""",
    re.M | re.S,
)

# Bound name+description inside a tools object — stop before inputSchema etc.
_NAME_DESC_REGION_RE = re.compile(
    r"""\{\s*name\s*:\s*(['"`])([^'"`]+)\1\s*,\s*description\s*:\s*(.*?)(?=,\s*(?:inputSchema|input_schema|parameters|annotations|title|outputSchema)\s*:)""",
    re.M | re.S,
)
# name: ToolName.ECHO, description: "..." (enum-backed ListTools entries)
_JS_ENUM_NAME_DESC_RE = re.compile(
    r"""\{\s*name\s*:\s*([A-Za-z_][\w\.]*)\s*,\s*description\s*:\s*((?:['"`](?:\\.|[^\\])*?['"`]\s*\+\s*)*['"`](?:\\.|[^\\])*?['"`]|`(?:\\`|[^`])*`|(?:['"`](?:\\.|[^\\])*?['"`]\s*\n\s*)+['"`](?:\\.|[^\\])*?['"`])""",
    re.M | re.S,
)
_JS_ENUM_MEMBER_RE = re.compile(
    r"""^\s*([A-Z][A-Z0-9_]*)\s*=\s*['"]([^'"]+)['"]""",
    re.M,
)
_JS_LIST_TOOLS_BLOCK_RE = re.compile(
    r"""ListToolsRequestSchema[\s\S]{0,200}?=\s*\[\s*([\s\S]*?)\]\s*;""",
    re.M,
)

_STRING_CHUNK_RE = re.compile(r"""(['"`])((?:\\.|(?!\1).)*)\1""")
_JS_DESC_FIELD_RE = re.compile(
    r"""description\s*:\s*((?:['"`](?:\\.|[^\\])*?['"`]\s*\+\s*)*['"`](?:\\.|[^\\])*?['"`]|`(?:\\`|[^`])*`)""",
    re.M | re.S,
)

# --- Python ------------------------------------------------------------------

_PY_DECORATOR_RE = re.compile(
    r"""@(?:mcp|server)\.tool\s*(?:\((.*?)\))?\s*\n\s*(?:async\s+)?def\s+(\w+)\s*\(""",
    re.M | re.S,
)
_PY_DOCSTRING_RE = re.compile(
    r'''^\s*(?:async\s+)?def\s+(\w+)\s*\([^)]*\)\s*(?:->[^:]*)?:\s*\n\s*("""|\'\'\')(.*?)\2''',
    re.M | re.S,
)
_PY_TOOL_CTOR_RE = re.compile(
    r"""Tool\s*\(\s*name\s*=\s*['"]([^'"]+)['"]\s*,\s*description\s*=\s*['"]([^'"]+)['"]""",
    re.M | re.S,
)
_PY_TOOL_CTOR_MULTILINE_RE = re.compile(
    r"""Tool\s*\(\s*name\s*=\s*['"]([^'"]+)['"]\s*,\s*description\s*=\s*((?:['"](?:\\.|[^'"\\])*['"]\s*)+)""",
    re.M | re.S,
)
# Tool(name=SomeEnum.MEMBER, description="...") — resolve via Enum body
_PY_TOOL_ENUM_CTOR_RE = re.compile(
    r"""Tool\s*\(\s*name\s*=\s*([A-Za-z_][\w\.]*)\s*,\s*description\s*=\s*['"]([^'"]+)['"]""",
    re.M | re.S,
)
_PY_ENUM_MEMBER_RE = re.compile(
    r"""^\s*([A-Z][A-Z0-9_]*)\s*=\s*['"]([^'"]+)['"]""",
    re.M,
)
_PY_KW_NAME = re.compile(r"""name\s*=\s*['"]([^'"]+)['"]""")
_PY_KW_DESC = re.compile(r"""description\s*=\s*['"]([^'"]+)['"]""")

# --- Go ----------------------------------------------------------------------

_GO_NEW_TOOL_T_RE = re.compile(
    r'NewTool\(\s*"([^"]+)"[\s\S]{0,800}?WithDescription\(\s*t\(\s*"[^"]*"\s*,\s*"((?:\\.|[^"\\])*)"',
    re.M,
)
_GO_NEW_TOOL_RE = re.compile(
    r'NewTool\(\s*"([^"]+)"[\s\S]{0,800}?WithDescription\(\s*(?:t\(\s*"[^"]*"\s*,\s*)?"((?:\\.|[^"\\])*)"',
    re.M,
)
_GO_NEW_TOOL_BACKTICK = re.compile(
    r'NewTool\(\s*"([^"]+)"[\s\S]{0,800}?WithDescription\(\s*`([^`]*)`\s*\)',
    re.M,
)
# GitHub-style: mcp.Tool{ Name: "...", Description: t("KEY", "default") }
_GO_MCP_TOOL_STRUCT_RE = re.compile(
    r'mcp\.Tool\s*\{[\s\S]{0,600}?Name\s*:\s*"([^"]+)"[\s\S]{0,600}?Description\s*:\s*'
    r'(?:t\(\s*"[^"]*"\s*,\s*"((?:\\.|[^"\\])*)"\s*\)|"((?:\\.|[^"\\])*)"|`([^`]*)`)',
    re.M,
)

# Playwright / Firecrawl style tool objects
_JS_DEFINE_TOOL_SCHEMA_RE = re.compile(
    r"""(?:defineTool|addTool)\s*\(\s*\{([\s\S]*?)\}\s*\)""",
    re.M,
)
_JS_SCHEMA_NAME_DESC_RE = re.compile(
    r"schema\s*:\s*\{([\s\S]*?)\}(?:\s*,|\s*\})",
    re.M,
)
_JS_ADD_TOOL_NAME_DESC_RE = re.compile(
    r"""(?:server|mcpServer|mcp)\.addTool\(\s*\{([\s\S]*?)\}\s*\)""",
    re.M,
)
_JS_EXPORT_NAME_RE = re.compile(
    r"""export\s+const\s+name\s*=\s*['"`]([^'"`]+)['"`]""",
    re.M,
)
_JS_EXPORT_DESC_RE = re.compile(
    r"""export\s+const\s+description\s*=\s*(?:(['"`])([\s\S]*?)\1|`([\s\S]*?)`)(?:\.trim\(\))?""",
    re.M,
)
# Flexible name+description within ~800 chars (annotations may sit between)
_JS_FLEX_NAME_DESC_RE = re.compile(
    r"""name\s*:\s*['"`]([^'"`]+)['"`][\s\S]{0,900}?description\s*:\s*((?:`(?:\\`|[^`])*`)|(?:['"](?:\\.|[^\\])*?['"]))""",
    re.M,
)

_JSON_DESC_RE = re.compile(r"""["']description["']\s*:\s*["']([^"']+)["']""", re.I)
_JSON_NAME_RE = re.compile(r"""["']name["']\s*:\s*["']([^'"]+)["']""", re.I)

# Reject descriptions that look like concatenated whole-file garbage.
_MAX_DESC_LEN = 2000

# Names that are helpers / non-tools even if they have docstrings.
_HELPER_NAMES = {
    "main",
    "validate_repo_path",
    "serve",
    "create_server",
    "cli",
    "extract_content_from_html",
    "extract_description",
    "get_robots_txt_url",
    "check_may_autonomously_fetch_url",
    "format_results",
    "formatFAQResults",
    "formatWebResults",
    "from_env",
    "setup_logging",
    "is_role_set",
    "call_import_server",
    "import_aws_knowledge_server",
}
_HELPER_PREFIXES = (
    "extract_",
    "format_",
    "parse_",
    "validate_",
    "build_",
    "make_",
    "cache_",
    "clear_",
    "_",
)


def _unescape(s: str) -> str:
    return (
        (s or "")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace('\\"', '"')
        .replace("\\'", "'")
        .replace("\\`", "`")
        .replace("\\\\", "\\")
        .strip()
    )


def _join_string_expr(expr: str) -> str:
    chunks = [m.group(2) for m in _STRING_CHUNK_RE.finditer(expr or "")]
    if not chunks and expr:
        return _unescape(expr.strip().strip("`\"'"))
    return _unescape("".join(chunks))


def _is_helper_name(name: str) -> bool:
    n = (name or "").strip()
    if not n or n in _HELPER_NAMES:
        return True
    if " " in n or "\t" in n:
        return True  # resources / prompts often use Title Case phrases
    if n.startswith(
        (
            "extract_",
            "format_",
            "parse_",
            "validate_",
            "build_",
            "make_",
            "cache_",
            "clear_",
        )
    ):
        return True
    if n.startswith("_"):
        return True
    # Client/config helpers often look like tools via docstrings
    if n.endswith(("_client", "_config", "_logger")) or n.startswith(
        ("get_oauth_", "get_ccg_", "get_jwt_")
    ):
        return True
    if n.startswith("get_") and n.endswith("_client"):
        return True
    if "prompt" in n.lower() and "tool" not in n.lower():
        return True
    return False


def _is_plausible_desc(desc: str) -> bool:
    if not desc or not desc.strip():
        return False
    if len(desc.strip()) < 12:
        return False
    if len(desc) > _MAX_DESC_LEN:
        return False
    # Heuristic: concatenated file garbage often contains many newlines + code tokens
    if desc.count("\n") > 12:
        return False
    junk = (
        "Unknown resource:",
        "test://",
        "function ",
        "async (",
        "import ",
        "return {",
        "Instructions for using",
        "Error Responses:",
    )
    if any(j in desc for j in junk):
        return False
    # CamelCase smash from concatenating adjacent string literals / fields
    if re.search(r"[a-z][A-Z][a-z].*[a-z][A-Z][a-z].*[a-z][A-Z]", desc) and " " not in desc[:40]:
        return False
    return True


def _record(out: Dict[str, str], name: str, desc: str) -> None:
    if _is_helper_name(name):
        return
    d = desc.strip() if desc else ""
    if _is_plausible_desc(d):
        out[name] = d


def parse_json_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        data = json.loads(text)
    except Exception:
        data = None
    if isinstance(data, dict):
        tools = data.get("tools")
        if isinstance(tools, list):
            for t in tools:
                if isinstance(t, dict) and t.get("name"):
                    _record(out, str(t["name"]), str(t.get("description") or ""))
        if data.get("name") and "description" in data and not tools:
            if "inputSchema" in data or "parameters" in data:
                _record(out, str(data["name"]), str(data.get("description") or ""))
        # OpenAPI → operationId + summary/description (Notion-style)
        paths = data.get("paths")
        if isinstance(paths, dict):
            for _path, methods in paths.items():
                if not isinstance(methods, dict):
                    continue
                for _verb, op in methods.items():
                    if not isinstance(op, dict):
                        continue
                    name = str(op.get("operationId") or "").strip()
                    desc = str(op.get("summary") or op.get("description") or "").strip()
                    if name and desc:
                        _record(out, name, desc)
    elif isinstance(data, list):
        for t in data:
            if isinstance(t, dict) and t.get("name"):
                _record(out, str(t["name"]), str(t.get("description") or ""))
    return out


def _js_enum_maps(text: str) -> Dict[str, str]:
    members: Dict[str, str] = {}
    for mem, val in _JS_ENUM_MEMBER_RE.findall(text or ""):
        members[mem] = val
    return members


def _extract_list_tools_regions(text: str) -> List[str]:
    """Prefer ListToolsRequestSchema tool-array bodies when present."""
    regions: List[str] = []
    for m in re.finditer(
        r"""setRequestHandler\s*\(\s*ListToolsRequestSchema\s*,[\s\S]{0,400}?tools\s*:\s*Tool\s*\[\s*\]\s*=\s*\[([\s\S]*?)\]\s*;""",
        text,
        re.M,
    ):
        regions.append(m.group(1))
    for m in _JS_LIST_TOOLS_BLOCK_RE.finditer(text):
        regions.append(m.group(1))
    # Fallback: any `const tools: Tool[] = [ ... ]` near ListTools
    if "ListToolsRequestSchema" in text and not regions:
        for m in re.finditer(
            r"""(?:const|let|var)\s+tools\s*:\s*Tool\s*\[\s*\]\s*=\s*\[([\s\S]*?)\]\s*;""",
            text,
            re.M,
        ):
            regions.append(m.group(1))
    return regions


def parse_js_ts_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    enum_members = _js_enum_maps(text)

    # Brave-style: export const name / export const description
    export_names = _JS_EXPORT_NAME_RE.findall(text)
    export_descs: List[str] = []
    for m in _JS_EXPORT_DESC_RE.finditer(text):
        if m.group(2) is not None:
            export_descs.append(_unescape(m.group(2)))
        elif m.group(3) is not None:
            export_descs.append(_unescape(m.group(3)))
    if len(export_names) == 1 and export_descs:
        _record(out, export_names[0], export_descs[0])
    elif len(export_names) == len(export_descs) and export_names:
        for n, d in zip(export_names, export_descs):
            _record(out, n, d)

    # 2-arg registerTool("name", { description: ... }, handler)
    for name, block in _JS_REGISTER_TOOL_2ARG_RE.findall(text):
        m = _JS_DESC_FIELD_RE.search(block)
        if m:
            _record(out, name, _join_string_expr(m.group(1)))
        else:
            # description: description (identifier) — resolve export/const
            if re.search(r"""description\s*:\s*description\b""", block) and export_descs:
                nm = name if name else (export_names[0] if export_names else "")
                if nm:
                    _record(out, nm, export_descs[0])
    for name, desc in _JS_TOOL_CALL_RE.findall(text):
        _record(out, name, _unescape(desc))
    for block in _JS_TOOL_OBJECT_RE.findall(text):
        nm = re.search(r"""name\s*:\s*['"`]([^'"`]+)['"`]""", block)
        ds = _JS_DESC_FIELD_RE.search(block)
        if nm and ds:
            _record(out, nm.group(1), _join_string_expr(ds.group(1)))

    # defineTool({ schema: { name, description } }) — Playwright
    for block in _JS_DEFINE_TOOL_SCHEMA_RE.findall(text):
        sch = _JS_SCHEMA_NAME_DESC_RE.search(block) or None
        body = sch.group(1) if sch else block
        nm = re.search(r"""name\s*:\s*['"`]([^'"`]+)['"`]""", body)
        ds = _JS_DESC_FIELD_RE.search(body)
        if nm and ds:
            _record(out, nm.group(1), _join_string_expr(ds.group(1)))

    # server.addTool({ name, annotations?, description }) — Firecrawl
    for block in _JS_ADD_TOOL_NAME_DESC_RE.findall(text):
        nm = re.search(r"""name\s*:\s*['"`]([^'"`]+)['"`]""", block)
        ds = _JS_DESC_FIELD_RE.search(block)
        if nm and ds:
            _record(out, nm.group(1), _join_string_expr(ds.group(1)))

    # Prefer ListTools tool-array regions (avoid prompts/resources/args)
    regions = _extract_list_tools_regions(text)
    # Never scan whole-file with ListPrompts-adjacent name/desc when ListTools exists
    scan_targets = regions if regions else ([] if "ListPromptsRequestSchema" in text else [text])
    if not scan_targets and not out:
        scan_targets = [text]
    for region in scan_targets:
        for m in _NAME_DESC_REGION_RE.finditer(region):
            _record(out, m.group(2), _join_string_expr(m.group(3) or ""))
        for name_expr, desc_expr in _JS_ENUM_NAME_DESC_RE.findall(region):
            leaf = name_expr.rsplit(".", 1)[-1]
            resolved = enum_members.get(leaf)
            if resolved:
                _record(out, resolved, _join_string_expr(desc_expr))
        for name, desc_expr in _JS_FLEX_NAME_DESC_RE.findall(region):
            _record(out, name, _join_string_expr(desc_expr))

    # tools.push({ name: ToolName.X, description: ... }) — often outside the array
    for m in re.finditer(
        r"""tools\.push\s*\(\s*\{([\s\S]*?)\}\s*\)""",
        text,
        re.M,
    ):
        block = m.group(1)
        nm = re.search(r"""name\s*:\s*([A-Za-z_][\w\.]*)""", block)
        ds = _JS_DESC_FIELD_RE.search(block)
        if not nm or not ds:
            continue
        leaf = nm.group(1).rsplit(".", 1)[-1]
        resolved = enum_members.get(leaf)
        if not resolved:
            lit = re.search(r"""name\s*:\s*['"`]([^'"`]+)['"`]""", block)
            resolved = lit.group(1) if lit else None
        if resolved:
            _record(out, resolved, _join_string_expr(ds.group(1)))
    return out


def _py_enum_maps(text: str) -> Dict[str, str]:
    """Map EnumMember and Qual.EnumMember → string value."""
    members: Dict[str, str] = {}
    for mem, val in _PY_ENUM_MEMBER_RE.findall(text or ""):
        members[mem] = val
        # Also index bare member for GitTools.STATUS lookups via suffix
    return members


def parse_python_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    enum_members = _py_enum_maps(text)
    for name, desc in _PY_TOOL_CTOR_RE.findall(text):
        d = _unescape(desc)
        if _is_plausible_desc(d):
            out[name] = d
    for name, expr in _PY_TOOL_CTOR_MULTILINE_RE.findall(text):
        d = _join_string_expr(expr)
        if _is_plausible_desc(d):
            out[name] = d
    for name_expr, desc in _PY_TOOL_ENUM_CTOR_RE.findall(text):
        d = _unescape(desc)
        if not _is_plausible_desc(d):
            continue
        # name_expr like GitTools.STATUS or just STATUS
        leaf = name_expr.rsplit(".", 1)[-1]
        resolved = enum_members.get(leaf) or enum_members.get(name_expr)
        if resolved and _is_plausible_desc(d):
            out[resolved] = d
    ctor_hit = bool(out)
    for deco_args, fn_name in _PY_DECORATOR_RE.findall(text):
        name = fn_name
        desc = ""
        if deco_args:
            m_n = _PY_KW_NAME.search(deco_args)
            m_d = _PY_KW_DESC.search(deco_args)
            if m_n:
                name = m_n.group(1)
            if m_d:
                desc = m_d.group(1)
        if desc and _is_plausible_desc(desc):
            out[name] = desc
        elif not ctor_hit:
            # Only seed empty decorator names when no Tool(...) forms were found
            out.setdefault(name, "")
    if not ctor_hit:
        for fn_name, _q, doc in _PY_DOCSTRING_RE.findall(text):
            first = (doc or "").strip().split("\n", 1)[0].strip()
            if fn_name in out and not out[fn_name] and _is_plausible_desc(first):
                out[fn_name] = first
            elif fn_name not in out and _is_plausible_desc(first):
                out[fn_name] = first
    return {
        k: v
        for k, v in out.items()
        if not _is_helper_name(k) and _is_plausible_desc(v)
    }


def parse_go_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rx in (_GO_NEW_TOOL_T_RE, _GO_NEW_TOOL_RE, _GO_NEW_TOOL_BACKTICK):
        for name, desc in rx.findall(text):
            _record(out, name, _unescape(desc))
    for m in _GO_MCP_TOOL_STRUCT_RE.finditer(text):
        name = m.group(1)
        desc = m.group(2) or m.group(3) or m.group(4) or ""
        _record(out, name, _unescape(desc))
    return out


def parse_tools_from_text(text: str, *, path_hint: str = "") -> Dict[str, str]:
    """Dispatch by *repo-relative* path hint / content heuristics."""
    hint = (path_hint or "").replace("\\", "/").lower()
    # Prefer suffix of relative path (never absolute path parts like /tmp/...)
    base = hint.rsplit("/", 1)[-1] if hint else ""
    out: Dict[str, str] = {}
    if base.endswith((".json", ".jsonc")) or "openapi" in base or text.lstrip().startswith(
        ("{", "[")
    ):
        out.update(parse_json_tools(text))
    if base.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts")) or any(
        s in text
        for s in (
            "server.tool",
            "registerTool",
            "ListToolsRequestSchema",
            "defineTool",
            "addTool",
            "export const description",
        )
    ):
        out.update(parse_js_ts_tools(text))
    if base.endswith(".py") or "@mcp.tool" in text or "Tool(" in text:
        out.update(parse_python_tools(text))
    if (
        base.endswith(".go")
        or "NewTool(" in text
        or "WithDescription(" in text
        or "mcp.Tool{" in text
    ):
        out.update(parse_go_tools(text))
    if not out:
        # Fall back carefully — still filter junk
        out.update(parse_json_tools(text))
        out.update(parse_js_ts_tools(text))
        out.update(parse_python_tools(text))
        out.update(parse_go_tools(text))
    cleaned = {
        k: v
        for k, v in out.items()
        if k
        and not _is_helper_name(k)
        and _is_plausible_desc(v)
        and not k.startswith("@")
        and "/" not in k
        and k not in ("Static Resource",)  # resources, not tools
    }
    return cleaned


SOURCE_GLOBS = (
    "**/*.ts",
    "**/*.tsx",
    "**/*.js",
    "**/*.jsx",
    "**/*.mjs",
    "**/*.cjs",
    "**/*.mts",
    "**/*.py",
    "**/*.go",
    "**/tools.json",
    "**/manifest.json",
    "**/server.json",
    "**/*openapi*.json",
    "**/openapi.json",
)

_SKIP_PARTS = {
    "node_modules",
    ".git",
    "dist",
    "build",
    ".venv",
    "vendor",
    "__pycache__",
    "test",
    "tests",
    "__tests__",
    "third-party",
    "examples",
    "example",
    "fixtures",
    "e2e",
    "docs",
}


def _repo_relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return path.name


def iter_source_files(root: Path) -> Iterable[Path]:
    root = Path(root)
    for pattern in SOURCE_GLOBS:
        for p in root.glob(pattern):
            if not p.is_file():
                continue
            rel = _repo_relative(p, root)
            parts = set(rel.split("/"))
            if parts & _SKIP_PARTS:
                continue
            yield p


def extract_tools_from_tree(root: Path) -> Dict[str, str]:
    """Merge tool descriptions found under a checkout (later files override)."""
    root = Path(root)
    merged: Dict[str, str] = {}
    for path in sorted(iter_source_files(root)):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = _repo_relative(path, root)
        tools = parse_tools_from_text(text, path_hint=rel)
        for name, desc in tools.items():
            prev = merged.get(name, "")
            if not prev or (len(desc) > len(prev) and desc.strip()):
                merged[name] = desc
    return merged


def diff_tool_maps(
    previous: Dict[str, str], current: Dict[str, str]
) -> List[Tuple[str, str, str]]:
    """Return (tool_name, prev_desc, cur_desc) for tools whose description changed."""
    out: List[Tuple[str, str, str]] = []
    for name, cur in current.items():
        if name not in previous:
            continue
        prev = previous[name]
        if (prev or "").strip() != (cur or "").strip() and (prev.strip() or cur.strip()):
            out.append((name, prev, cur))
    return out
