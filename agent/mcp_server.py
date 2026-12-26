import sys
from pathlib import Path
from typing import Annotated

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from agent.tools import CodingToolbox

if len(sys.argv) < 2:
    raise SystemExit("usage: mcp_server.py <workspace_dir>")

tb = CodingToolbox(Path(sys.argv[1]))
mcp = FastMCP("coding-tools")


@mcp.tool()
def read_file(
    path: Annotated[str, Field(description="Relative path inside the workspace, e.g. 'test_detect.py'")]
) -> str:
    """Read a UTF-8 text file from the workspace and return its content.
    Use it to read the tests (test_detect.py) or your own detect.py.
    Do NOT use it on images or .pt weight files (binary)."""
    return tb.read_file(path)


@mcp.tool()
def write_file(
    path: Annotated[str, Field(description="Must be exactly 'detect.py'")],
    content: Annotated[str, Field(description="The complete new content of the file")],
) -> str:
    """Create or overwrite detect.py with the given full content.
    Only detect.py is writable; test files and config files are refused.
    Always send the whole file, not a diff."""
    return tb.write_file(path, content)


@mcp.tool()
def grep(
    pattern: Annotated[str, Field(description="Python regular expression")],
    path: Annotated[str, Field(description="File or folder inside the workspace")] = ".",
) -> str:
    """Search .py files for a regex and return up to 50 matching lines as file:line: text.
    Use it to find where something is defined. Not for reading a whole file."""
    return tb.grep(pattern, path)


@mcp.tool()
def run_tests() -> str:
    """Run pytest on the workspace inside an isolated Docker sandbox (no network)
    and return the test output. Call it after every change to detect.py and
    before you finish."""
    return tb.run_tests()


@mcp.tool()
def write_todos(
    todos: Annotated[list[str], Field(description="The full plan, one short step per item")],
    done: Annotated[list[int] | None, Field(description="0-based indices of finished steps")] = None,
) -> str:
    """Write or update the plan. Call it first with 3-5 steps, then again after each step."""
    return tb.write_todos(todos, done)


if __name__ == "__main__":
    mcp.run()  # stdio transport
