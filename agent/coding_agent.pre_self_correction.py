import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent.sandbox import run_tests, SandboxError


# ============================================================
# PARAMETERS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = (PROJECT_ROOT / "workspace").resolve()

MAX_ITERATIONS = 15
MAX_FILE_SIZE = 1_000_000

SYSTEM_PROMPT = """
You are an autonomous coding agent.

Your task is to implement the user's programming instructions
inside the provided workspace.

Available tools:
- list_files
- read_file
- write_file
- run_tests

Rules:
1. Inspect the workspace before making changes.
2. Understand the task before writing code.
3. Only create or modify files inside the workspace.
4. Never modify, delete, or overwrite test files.
5. Never modify the original test suite.
6. Use tools instead of pretending to execute code.
7. Run tests after implementation.
8. If tests fail, analyze the error and fix the implementation.
9. Repeat testing until tests pass or the iteration limit is reached.
10. Never claim tests passed unless run_tests returned success=true.
11. After any code modification, run_tests must be called again.
12. Do not provide a successful final report before a successful test run.
13. Do not modify files outside the workspace.
14. Provide a clear final report describing changes and test results.

For the YOLO task:
- Create detect.py.
- Implement detect(image_path).
- Use the ultralytics YOLO model.
- Return a list of dictionaries.
- Each dictionary must contain:
  label: string
  confidence: float between 0 and 1
  box: [x1, y1, x2, y2] in pixel coordinates.
"""


# ============================================================
# LLM CLIENT
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
MODEL = os.getenv("MODEL")

if not api_key or not base_url or not MODEL:
    raise RuntimeError(
        "Missing OPENAI_API_KEY, OPENAI_BASE_URL, or MODEL in .env"
    )

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=300.0,
    max_retries=2,
)


# ============================================================
# WORKSPACE SECURITY
# ============================================================

def resolve_workspace_path(relative_path: str) -> Path:
    path = (WORKSPACE / relative_path).resolve()

    if not path.is_relative_to(WORKSPACE):
        raise ValueError("Access outside workspace is forbidden.")

    if path == WORKSPACE:
        raise ValueError("A file path is required.")

    return path


def is_protected_file(path: Path) -> bool:
    try:
        relative_path = path.resolve().relative_to(WORKSPACE)
    except ValueError:
        return True

    parts = {part.lower() for part in relative_path.parts}
    name = relative_path.name.lower()

    return (
        "tests" in parts
        or "test" in parts
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def protected_file_snapshot() -> dict:
    snapshot = {}

    for path in WORKSPACE.rglob("*"):
        if path.is_file() and is_protected_file(path):
            relative_path = str(path.relative_to(WORKSPACE))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            snapshot[relative_path] = digest

    return snapshot


# ============================================================
# TOOL IMPLEMENTATIONS
# ============================================================

def list_files(directory: str = ".") -> dict:
    target = (WORKSPACE / directory).resolve()

    if not target.is_relative_to(WORKSPACE):
        raise ValueError("Access outside workspace is forbidden.")

    if not target.is_dir():
        raise ValueError("Directory does not exist.")

    files = []

    for item in sorted(target.rglob("*")):
        if not item.is_file():
            continue

        try:
            relative_path = item.relative_to(WORKSPACE)
        except ValueError:
            continue

        if any(
            part in {".git", "__pycache__", ".pytest_cache"}
            for part in relative_path.parts
        ):
            continue

        files.append(str(relative_path))

        if len(files) >= 200:
            break

    return {"files": files}


def read_file(path: str) -> dict:
    target = resolve_workspace_path(path)

    if not target.is_file():
        raise ValueError(f"File does not exist: {path}")

    if target.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File is too large to read.")

    content = target.read_text(encoding="utf-8")

    return {
        "path": path,
        "content": content
    }


def write_file(path: str, content: str) -> dict:
    target = resolve_workspace_path(path)

    if is_protected_file(target):
        raise PermissionError("Modifying test files is forbidden.")

    encoded_content = content.encode("utf-8")

    if len(encoded_content) > MAX_FILE_SIZE:
        raise ValueError("File exceeds maximum allowed size.")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    return {
        "success": True,
        "path": str(target.relative_to(WORKSPACE)),
        "bytes_written": len(encoded_content)
    }


def execute_tests() -> dict:
    result = run_tests(WORKSPACE)

    return {
        "success": result["success"],
        "returncode": result["returncode"],
        "stdout": result["stdout"][-12000:],
        "stderr": result["stderr"][-12000:]
    }


# ============================================================
# TOOL DEFINITIONS
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Relative directory path."
                    }
                },
                "required": ["directory"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or update a workspace file. Test files are protected.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest inside the isolated Docker sandbox.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False
            }
        }
    }
]


# ============================================================
# TOOL DISPATCHER
# ============================================================

def execute_tool(name: str, arguments: dict) -> dict:
    try:
        if name == "list_files":
            return list_files(**arguments)

        if name == "read_file":
            return read_file(**arguments)

        if name == "write_file":
            return write_file(**arguments)

        if name == "run_tests":
            return execute_tests()

        return {"error": f"Unknown tool: {name}"}

    except Exception as exc:
        return {
            "error": f"{type(exc).__name__}: {str(exc)}"
        }


# ============================================================
# AGENT LOOP
# ============================================================

def run_agent(user_instruction: str) -> str:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_instruction
        }
    ]

    initial_test_snapshot = protected_file_snapshot()
    tests_passed = False

    print("\n[Agent] Starting...")
    print(f"[Agent] Model: {MODEL}")
    print(f"[Agent] Workspace: {WORKSPACE}")

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n[Agent] Iteration {iteration}/{MAX_ITERATIONS}")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto"
        )

        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        tool_calls = message.tool_calls or []

        if not tool_calls:
            current_snapshot = protected_file_snapshot()

            if current_snapshot != initial_test_snapshot:
                print("[Security Error] A protected test file changed.")
                return "Agent stopped: protected test files were modified."

            if not tests_passed:
                print("[Agent] A successful test run is required.")

                messages.append({
                    "role": "user",
                    "content": (
                        "You cannot finish yet. Call run_tests and inspect "
                        "the result. If tests fail, fix the implementation "
                        "and run tests again. Do not claim success without "
                        "a successful run_tests result."
                    )
                })
                continue

            final_answer = message.content or "Tests passed."

            print("\n========== FINAL REPORT ==========")
            print(final_answer)
            print("==================================")

            return final_answer

        for tool_call in tool_calls:
            tool_name = tool_call.function.name

            try:
                arguments = json.loads(tool_call.function.arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {}

            print(f"[Tool] Executing: {tool_name}")

            result = execute_tool(tool_name, arguments)

            if tool_name == "write_file" and result.get("success"):
                tests_passed = False

            if tool_name == "run_tests":
                tests_passed = result.get("success", False)

            print(
                "[Tool] Result:",
                json.dumps(result, ensure_ascii=False)[:1500]
            )

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result, ensure_ascii=False)
            })

    print("\n[Agent] Maximum iterations reached.")
    return "Agent stopped because the iteration limit was reached."


# ============================================================
# MAIN
# ============================================================

def main():
    global WORKSPACE

    parser = argparse.ArgumentParser(
        description="Autonomous coding agent powered by Groq."
    )

    parser.add_argument(
        "--workspace",
        default=str(PROJECT_ROOT / "workspace"),
        help="Path to the workspace directory."
    )

    parser.add_argument(
        "instruction",
        nargs="*",
        help="Natural-language coding instruction."
    )

    args = parser.parse_args()

    WORKSPACE = Path(args.workspace).resolve()

    if not WORKSPACE.is_dir():
        print(f"[Error] Workspace does not exist: {WORKSPACE}")
        sys.exit(1)

    instruction = " ".join(args.instruction).strip()

    if not instruction:
        instruction = input("Enter your coding task: ").strip()

    if not instruction:
        print("No instruction provided.")
        sys.exit(1)

    try:
        result = run_agent(instruction)

        if "iteration limit" in result.lower() or "stopped" in result.lower():
            sys.exit(1)

    except SandboxError as exc:
        print(f"[Sandbox Error] {exc}")
        sys.exit(1)

    except Exception as exc:
        print(f"[Agent Error] {type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

