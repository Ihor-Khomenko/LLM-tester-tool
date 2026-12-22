"""Upstream-style Python MCP Tool(name=..., description=...) constructors (git server)."""

from mcp.types import Tool

TOOLS = [
    Tool(
        name="git_status",
        description="Shows the working tree status",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_diff_unstaged",
        description="Shows changes in the working directory that are not yet staged",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_diff_staged",
        description="Shows changes that are staged for commit",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_diff",
        description="Shows differences between commits or working tree",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_commit",
        description="Records changes to the repository",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_add",
        description="Adds file contents to the staging area",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_reset",
        description="Unstages all staged changes",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_log",
        description="Shows the commit logs",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_create_branch",
        description="Creates a new branch",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_checkout",
        description="Switches branches",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_show",
        description="Shows the contents of a commit",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="git_init",
        description="Initializes a Git repository",
        inputSchema={"type": "object", "properties": {}},
    ),
]
