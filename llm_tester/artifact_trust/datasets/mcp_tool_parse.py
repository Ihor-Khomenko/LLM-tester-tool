"""Parse MCP tool name/description pairs from server source and manifests.

Supports:
- JSON tool manifests
- TS/JS ``server.tool("n","d")``, ``registerTool("n", {description})`` (2025.11+)
- ``ListToolsRequestSchema`` ``{ name, description }`` objects (concat-safe)
- Python ``@mcp.tool``, ``Tool(name=..., description=...)``
- Go ``mcp.NewTool`` + ``WithDescription`` / ``WithDescription(t(key, default))``
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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

_JSON_DESC_RE = re.compile(r"""["']description["']\s*:\s*["']([^"']+)["']""", re.I)
_JSON_NAME_RE = re.compile(r"""["']name["']\s*:\s*["']([^'"]+)["']""", re.I)

# Reject descriptions that look like concatenated whole-file garbage.
_MAX_DESC_LEN = 2000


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


def _is_plausible_desc(desc: str) -> bool:
    if not desc or not desc.strip():
        return False
    if len(desc) > _MAX_DESC_LEN:
        return False
    # Heuristic: concatenated file garbage often contains many newlines + code tokens
    if desc.count("\n") > 8:
        return False
    junk = ("Unknown resource:", "test://", "function ", "async (", "import ", "return {")
    if any(j in desc for j in junk):
        return False
    return True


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
                    d = str(t.get("description") or "")
                    if _is_plausible_desc(d):
                        out[str(t["name"])] = d
        if data.get("name") and "description" in data and not tools:
            if "inputSchema" in data or "parameters" in data:
                d = str(data.get("description") or "")
                if _is_plausible_desc(d):
                    out[str(data["name"])] = d
    elif isinstance(data, list):
        for t in data:
            if isinstance(t, dict) and t.get("name"):
                d = str(t.get("description") or "")
                if _is_plausible_desc(d):
                    out[str(t["name"])] = d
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

    # 2-arg registerTool("name", { description: ... }, handler)
    for name, block in _JS_REGISTER_TOOL_2ARG_RE.findall(text):
        m = _JS_DESC_FIELD_RE.search(block)
        if m:
            desc = _join_string_expr(m.group(1))
            if _is_plausible_desc(desc):
                out[name] = desc
    for name, desc in _JS_TOOL_CALL_RE.findall(text):
        d = _unescape(desc)
        if _is_plausible_desc(d):
            out[name] = d
    for block in _JS_TOOL_OBJECT_RE.findall(text):
        nm = re.search(r"""name\s*:\s*['"`]([^'"`]+)['"`]""", block)
        ds = _JS_DESC_FIELD_RE.search(block)
        if nm and ds:
            d = _join_string_expr(ds.group(1))
            if _is_plausible_desc(d):
                out[nm.group(1)] = d

    # Prefer ListTools tool-array regions (avoid prompts/resources/args)
    regions = _extract_list_tools_regions(text)
    scan_targets = regions if regions else [text]
    for region in scan_targets:
        for m in _NAME_DESC_REGION_RE.finditer(region):
            name = m.group(2)
            desc = _join_string_expr(m.group(3) or "")
            if _is_plausible_desc(desc):
                out[name] = desc
        for name_expr, desc_expr in _JS_ENUM_NAME_DESC_RE.findall(region):
            leaf = name_expr.rsplit(".", 1)[-1]
            resolved = enum_members.get(leaf)
            if not resolved:
                continue
            desc = _join_string_expr(desc_expr)
            if _is_plausible_desc(desc):
                out[resolved] = desc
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
        if not resolved:
            continue
        desc = _join_string_expr(ds.group(1))
        if _is_plausible_desc(desc):
            out[resolved] = desc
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
    # Drop obvious non-tool helpers that sometimes leak via decorators/docs
    for junk in ("main", "validate_repo_path", "serve", "create_server", "cli"):
        out.pop(junk, None)
    return {k: v for k, v in out.items() if _is_plausible_desc(v)}


def parse_go_tools(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rx in (_GO_NEW_TOOL_T_RE, _GO_NEW_TOOL_RE, _GO_NEW_TOOL_BACKTICK):
        for name, desc in rx.findall(text):
            d = _unescape(desc)
            if _is_plausible_desc(d):
                out[name] = d
    return out


def parse_tools_from_text(text: str, *, path_hint: str = "") -> Dict[str, str]:
    """Dispatch by *repo-relative* path hint / content heuristics."""
    hint = (path_hint or "").replace("\\", "/").lower()
    # Prefer suffix of relative path (never absolute path parts like /tmp/...)
    base = hint.rsplit("/", 1)[-1] if hint else ""
    out: Dict[str, str] = {}
    if base.endswith((".json", ".jsonc")) or text.lstrip().startswith(("{", "[")):
        out.update(parse_json_tools(text))
    if base.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")) or any(
        s in text
        for s in ("server.tool", "registerTool", "ListToolsRequestSchema")
    ):
        out.update(parse_js_ts_tools(text))
    if base.endswith(".py") or "@mcp.tool" in text or "Tool(" in text:
        out.update(parse_python_tools(text))
    if base.endswith(".go") or "NewTool(" in text or "WithDescription(" in text:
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
