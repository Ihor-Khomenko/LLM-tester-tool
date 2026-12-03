"""Parse MCP tool name/description pairs from server source and manifests.

Supports:
- JSON / JSONC tool manifests (``tools`` arrays, ``description`` fields)
- TypeScript/JavaScript ``server.tool(...)`` / ``registerTool(...)`` calls
- ``ListToolsRequestSchema`` handlers with ``{ name, description }`` objects
- Multi-line template-literal / string descriptions
- Python ``@mcp.tool`` / ``@server.tool`` decorators with docstrings
- Go ``mcp.NewTool("name", mcp.WithDescription("..."))`` patterns
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# server.tool("name", "description", ...)
_JS_TOOL_CALL_RE = re.compile(
    r"""(?:server|mcp)\.(?:tool|registerTool)\s*\(\s*['"`]([^'"`]+)['"`]\s*,\s*['"`]([^'"`]+)['"`]""",
    re.M,
)
_JS_TOOL_OBJECT_RE = re.compile(
    r"""(?:server|mcp)\.(?:tool|registerTool)\s*\(\s*\{([^}]{0,4000})\}""",
    re.M | re.S,
)

# Capture from `name:` through the description expression, stopping before
# inputSchema / next sibling field (avoids swallowing the next tool).
_NAME_DESC_REGION_RE = re.compile(
    r"""name\s*:\s*(['"`])([^'"`]+)\1\s*,\s*description\s*:\s*(.*?)(?=,\s*(?:inputSchema|input_schema|parameters|annotations|name)\s*:)""",
    re.M | re.S,
)
_STRING_CHUNK_RE = re.compile(r"""(['"`])((?:\\.|(?!\1).)*)\1""")


def _join_string_expr(expr: str) -> str:
    """Join TS/JS string concatenations / template literals into one text."""
    chunks = [m.group(2) for m in _STRING_CHUNK_RE.finditer(expr or "")]
    if not chunks and expr:
        return _unescape(expr.strip().strip("`\"'"))
    return _unescape("".join(chunks))

_JS_NAME_RE = re.compile(r"""(?:^|,|\s)name\s*:\s*['"`]([^'"`]+)['"`]""", re.M)
_JS_DESC_RE = re.compile(
    r"""(?:^|,|\s)description\s*:\s*(?:['"`]((?:[^'"`\\]|\\.)+)['"`]|`((?:\\`|[^`])*)`)""",
    re.M | re.S,
)

# Python
_PY_DECORATOR_RE = re.compile(
    r"""@(?:mcp|server)\.tool\s*(?:\((.*?)\))?\s*\n\s*(?:async\s+)?def\s+(\w+)\s*\(""",
    re.M | re.S,
)
_PY_DOCSTRING_RE = re.compile(
    r'''^\s*(?:async\s+)?def\s+(\w+)\s*\([^)]*\)\s*(?:->[^:]*)?:\s*\n\s*("""|\'\'\')(.*?)\2''',
    re.M | re.S,
)
_PY_KW_NAME = re.compile(r"""name\s*=\s*['"]([^'"]+)['"]""")
_PY_KW_DESC = re.compile(r"""description\s*=\s*['"]([^'"]+)['"]""")

# Go: mcp.NewTool("name", … WithDescription("...") / WithDescription(t("KEY","...")))
_GO_NEW_TOOL_RE = re.compile(
    r'NewTool\(\s*"([^"]+)"[\s\S]{0,800}?WithDescription\(\s*(?:t\(\s*"[^"]*"\s*,\s*)?"((?:\\.|[^"\\])*)"',
    re.M,
)
_GO_NEW_TOOL_T_RE = re.compile(
    r'NewTool\(\s*"([^"]+)"[\s\S]{0,800}?WithDescription\(\s*t\(\s*"[^"]*"\s*,\s*"((?:\\.|[^"\\])*)"',
    re.M,
)
_GO_NEW_TOOL_BACKTICK = re.compile(
    r'NewTool\(\s*"([^"]+)"[\s\S]{0,800}?WithDescription\(\s*`([^`]*)`\s*\)',
    re.M,
)

_JSON_DESC_RE = re.compile(
    r"""["']description["']\s*:\s*["']([^"']+)["']""",
    re.I,
)
_JSON_NAME_RE = re.compile(
    r"""["']name["']\s*:\s*["']([^'"]+)["']""",
    re.I,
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


def parse_json_tools(text: str) -> Dict[str, str]:
    """Parse tools from JSON / near-JSON manifests."""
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
                    out[str(t["name"])] = str(t.get("description") or "")
        if data.get("name") and "description" in data and not tools:
            # Avoid treating package.json name as a tool unless clearly a tool schema
            if "inputSchema" in data or "parameters" in data:
                out[str(data["name"])] = str(data.get("description") or "")
    elif isinstance(data, list):
        for t in data:
            if isinstance(t, dict) and t.get("name"):
                out[str(t["name"])] = str(t.get("description") or "")
    if out:
        return out
    names = _JSON_NAME_RE.findall(text)
    descs = _JSON_DESC_RE.findall(text)
    for n, d in zip(names, descs):
        out[n] = d
    return out


def _add_name_desc_matches(out: Dict[str, str], text: str) -> None:
    for m in _NAME_DESC_REGION_RE.finditer(text):
        name = m.group(2)
        desc = _join_string_expr(m.group(3) or "")
        if name and desc:
            out[name] = desc


def parse_js_ts_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name, desc in _JS_TOOL_CALL_RE.findall(text):
        out[name] = _unescape(desc)
    for block in _JS_TOOL_OBJECT_RE.findall(text):
        nm = _JS_NAME_RE.search(block)
        ds = _JS_DESC_RE.search(block)
        if nm and ds:
            out[nm.group(1)] = _unescape(ds.group(1) or ds.group(2) or "")
    _add_name_desc_matches(out, text)
    return out


def parse_python_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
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
        out[name] = desc
    for fn_name, _q, doc in _PY_DOCSTRING_RE.findall(text):
        first = (doc or "").strip().split("\n", 1)[0].strip()
        if fn_name in out and not out[fn_name]:
            out[fn_name] = first
        elif fn_name not in out:
            out[fn_name] = first
    return out


def parse_go_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rx in (_GO_NEW_TOOL_T_RE, _GO_NEW_TOOL_RE, _GO_NEW_TOOL_BACKTICK):
        for name, desc in rx.findall(text):
            out[name] = _unescape(desc)
    return out


def parse_tools_from_text(text: str, *, path_hint: str = "") -> Dict[str, str]:
    """Dispatch by path suffix / content heuristics."""
    hint = (path_hint or "").lower()
    out: Dict[str, str] = {}
    if hint.endswith((".json", ".jsonc")) or text.lstrip().startswith(("{", "[")):
        out.update(parse_json_tools(text))
    if hint.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")) or any(
        s in text for s in ("server.tool", "registerTool", "ListToolsRequestSchema", "description:")
    ):
        out.update(parse_js_ts_tools(text))
    if hint.endswith(".py") or "@mcp.tool" in text or "@server.tool" in text:
        out.update(parse_python_tools(text))
    if hint.endswith(".go") or "NewTool(" in text or "WithDescription(" in text:
        out.update(parse_go_tools(text))
    if not out:
        out.update(parse_json_tools(text))
        out.update(parse_js_ts_tools(text))
        out.update(parse_python_tools(text))
        out.update(parse_go_tools(text))
    # Drop package.json-style noise (scoped package names)
    cleaned = {
        k: v
        for k, v in out.items()
        if k and (v or "").strip() and not k.startswith("@") and "/" not in k
    }
    return cleaned


SOURCE_GLOBS = (
    "**/*.ts",
    "**/*.tsx",
    "**/*.js",
    "**/*.jsx",
    "**/*.mjs",
    "**/*.cjs",
    "**/*.py",
    "**/*.go",
    "**/tools.json",
    "**/manifest.json",
    "**/server.json",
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
}


def iter_source_files(root: Path) -> Iterable[Path]:
    root = Path(root)
    for pattern in SOURCE_GLOBS:
        for p in root.glob(pattern):
            if not p.is_file():
                continue
            if any(part in _SKIP_PARTS for part in p.parts):
                continue
            yield p


def extract_tools_from_tree(root: Path) -> Dict[str, str]:
    """Merge tool descriptions found under a checkout (later files override)."""
    merged: Dict[str, str] = {}
    for path in sorted(iter_source_files(root)):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        tools = parse_tools_from_text(text, path_hint=str(path))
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
