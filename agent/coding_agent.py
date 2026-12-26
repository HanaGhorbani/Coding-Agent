import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, APITimeoutError, APIConnectionError

from agent.sandbox import run_tests, SandboxError


# ============================================================
# PARAMETERS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = (PROJECT_ROOT / "workspace").resolve()

MAX_ITERATIONS = 20
MAX_FILE_SIZE = 1_000_000
MAX_MODEL_RETRIES = 2
REQUEST_TIMEOUT = 300.0
MAX_NO_PROGRESS_ROUNDS = 8
MAX_TOOL_RESULT_CHARS = 24_000

IGNORED_DIRECTORY_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
}

BINARY_EXTENSIONS = {
    ".pt", ".pth", ".onnx", ".engine", ".bin", ".safetensors",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff",
    ".mp3", ".wav", ".mp4", ".avi", ".mov", ".pdf", ".zip",
    ".7z", ".gz", ".tar", ".dll", ".exe", ".so", ".pyd",
}

SYSTEM_PROMPT = """
You are an autonomous software engineering agent.

Your job is to understand the user's programming task, inspect the workspace,
implement a correct solution, run tests, diagnose failures, and independently
correct your implementation.

AVAILABLE TOOLS:
- list_files
- read_file
- write_file
- run_tests

GENERAL RULES:
1. Inspect the workspace before modifying files.
2. Understand existing code, dependencies, interfaces, and project structure.
3. Only create or modify files inside the workspace.
4. Never modify, delete, or overwrite test files.
5. Use tools to inspect, modify, and test files.
6. Do not assume an implementation is correct without testing it.
7. Never claim tests passed unless run_tests returned success=true.
8. Do not invent tool results or claim to have executed code without using tools.
9. Provide an accurate final report describing changes and test results.

IMPLEMENTATION RULES:
- Read relevant tests and implementation files before making assumptions.
- Respect the requested framework and local assets.
- If the task specifies local weights or local files, prefer those assets.
- Do not introduce network dependencies unless the task explicitly requires them.
- Do not hardcode expected test outputs or bypass validation.
- Make the smallest appropriate implementation change.

ERROR-RECOVERY RULES:
- When a test fails, use the traceback as evidence.
- The ANALYZE phase is diagnosis only; the REPAIR phase must change implementation code.
- In REPAIR, after reviewing the failure and relevant source, call write_file with a corrected implementation.
- Reading files, listing files, explaining the error, or repeating run_tests is NOT a repair.
- Do not call run_tests again until write_file reports changed=true.
- For a task specifying YOLOv8 and local yolov8n.pt weights, use the installed ultralytics package (from ultralytics import YOLO) and load the local weight file. Do not use torch.hub or the YOLOv5 repository.
- For this detection task, detect.py MUST define a top-level function named detect(image_path). Do not run inference, open an image, or call model(...) at module import time.
- Resolve the model path relative to the detect.py file, e.g. Path(__file__).resolve().parent / "yolov8n.pt"; never assume the process current working directory.
- Load the model with YOLO(str(model_path)); perform inference inside detect(image_path).
- Return a list of dictionaries. Every dictionary must contain: label (non-empty str), confidence (float), and box (a list of four numeric pixel coordinates [x1, y1, x2, y2]). Convert class IDs through result.names, confidence with float(...), and coordinates with result.boxes.xyxy.
- Keep all inference code inside detect(image_path), and ensure importing detect.py does not perform inference.
- Before calling write_file, use exactly the tool arguments {"path": "detect.py", "content": "..."}. Do not use filename, file_path, code, or other argument names.
- Distinguish the immediate exception from its underlying cause.
- Check whether the code is using the correct library, API, input format,
  file path, and runtime environment.
- A failed implementation is evidence that the previous hypothesis may be wrong.
- Do not repeat an implementation that has already failed.
- After receiving a diagnosis phase message, implement the proposed correction.
- If the diagnosis is uncertain, inspect the relevant source and gather evidence.
- After changing implementation code, run tests again.
- If run_tests reports that no source files changed since the previous failure,
  do not call run_tests again until you make a meaningful source change.

TOOL USAGE:
- list_files: inspect workspace structure.
- read_file: read text source, tests, and configuration files.
- Binary assets cannot be read as text. Their paths and existence are still useful.
- write_file: create or update implementation files only.
- run_tests: run pytest inside the isolated Docker sandbox.
- Do not repeatedly list or reread unchanged files without a reason.

FINAL REPORT:
Report what was implemented, which tests were executed, and their actual results.
Clearly disclose unresolved failures or limitations.
"""


# ============================================================
# LLM CLIENT
# ============================================================

load_dotenv(PROJECT_ROOT / ".env", override=True)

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
    timeout=REQUEST_TIMEOUT,
    max_retries=0,
)


def request_model(messages, allow_tools=True):
    """Call the model, optionally disabling all tool calls for diagnosis."""
    for attempt in range(MAX_MODEL_RETRIES + 1):
        try:
            request_args = {
                "model": MODEL,
                "messages": messages,
                "extra_body": {"reasoning_effort": "none"},
            }

            if allow_tools:
                request_args["tools"] = TOOLS
                request_args["tool_choice"] = "auto"
            else:
                request_args["tool_choice"] = "none"

            return client.chat.completions.create(**request_args)

        except (APITimeoutError, APIConnectionError) as exc:
            if attempt >= MAX_MODEL_RETRIES:
                raise

            wait_seconds = 5 * (attempt + 1)
            print(
                f"[Agent Warning] Model request failed: "
                f"{type(exc).__name__}. "
                f"Retrying in {wait_seconds} seconds "
                f"({attempt + 1}/{MAX_MODEL_RETRIES})."
            )
            time.sleep(wait_seconds)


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


def is_probably_text_file(path: Path, data: bytes = None) -> bool:
    """Return False for known binary formats and data that is not UTF-8 text."""
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return False

    if data is None:
        try:
            data = path.read_bytes()
        except OSError:
            return False

    if b"\x00" in data:
        return False

    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False

    return True


def workspace_source_snapshot() -> dict:
    """
    Hash readable, non-test workspace files.
    Binary assets, protected tests, and generated/cache directories are excluded.
    """
    snapshot = {}

    for path in WORKSPACE.rglob("*"):
        if not path.is_file() or is_protected_file(path):
            continue

        relative_path = path.relative_to(WORKSPACE)

        if any(
            part.lower() in IGNORED_DIRECTORY_NAMES
            for part in relative_path.parts
        ):
            continue

        try:
            if path.stat().st_size > MAX_FILE_SIZE:
                continue

            data = path.read_bytes()
            if not is_probably_text_file(path, data):
                continue

            snapshot[str(relative_path)] = hashlib.sha256(data).hexdigest()

        except OSError:
            continue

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
            part.lower() in IGNORED_DIRECTORY_NAMES
            for part in relative_path.parts
        ):
            continue

        file_type = (
            "binary asset"
            if item.suffix.lower() in BINARY_EXTENSIONS
            else "file"
        )
        files.append({
            "path": str(relative_path),
            "type": file_type,
            "size_bytes": item.stat().st_size,
        })

        if len(files) >= 200:
            break

    return {"files": files}


def read_file(path: str) -> dict:
    target = resolve_workspace_path(path)

    if not target.is_file():
        raise ValueError(f"File does not exist: {path}")

    if target.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File is too large to read.")

    data = target.read_bytes()

    if not is_probably_text_file(target, data):
        return {
            "error": (
                f"{path} is a binary file and cannot be read as text. "
                "The file exists and may still be referenced by the code."
            ),
            "path": path,
            "binary": True,
        }

    return {
        "path": path,
        "content": data.decode("utf-8"),
        "binary": False,
    }


def write_file(path: str, content: str) -> dict:
    target = resolve_workspace_path(path)

    if is_protected_file(target):
        raise PermissionError("Modifying test files is forbidden.")

    encoded_content = content.encode("utf-8")

    if len(encoded_content) > MAX_FILE_SIZE:
        raise ValueError("File exceeds maximum allowed size.")

    if target.is_file():
        try:
            existing_content = target.read_bytes()
        except OSError:
            existing_content = None

        if existing_content == encoded_content:
            return {
                "success": False,
                "changed": False,
                "path": str(target.relative_to(WORKSPACE)),
                "error": (
                    "The file already contains exactly this content. "
                    "No write was performed. Make a meaningful correction."
                ),
            }

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    return {
        "success": True,
        "changed": True,
        "path": str(target.relative_to(WORKSPACE)),
        "bytes_written": len(encoded_content),
    }


def execute_tests() -> dict:
    result = run_tests(WORKSPACE)

    return {
        "success": result["success"],
        "returncode": result["returncode"],
        "stdout": result["stdout"][-MAX_TOOL_RESULT_CHARS:],
        "stderr": result["stderr"][-MAX_TOOL_RESULT_CHARS:],
    }


# ============================================================
# TOOL DEFINITIONS
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List workspace files with their type and size. "
                "Binary assets such as .pt and image files are listed but "
                "must not be read using read_file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Relative directory path.",
                    }
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text file from the workspace. "
                "This tool does not read binary assets, model weights, "
                "images, or other binary files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to a text file.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or update an implementation file. REQUIRED arguments are "
                "path (workspace-relative filename) and content (complete file text). "
                "Call with exactly {path, content}; do not use filename or file_path. "
                "Test files are protected. Writing identical content is rejected."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run pytest inside the isolated Docker sandbox. "
                "After a failed test run, source files must be changed before "
                "this tool can execute again."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
]


# ============================================================
# TOOL DISPATCHER
# ============================================================

def execute_tool(
    name: str,
    arguments: dict,
    last_failed_snapshot=None,
) -> dict:
    try:
        if name == "list_files":
            return list_files(**arguments)

        if name == "read_file":
            return read_file(**arguments)

        if name == "write_file":
            # Some smaller/local models occasionally emit filename instead of
            # the declared path parameter. Normalize that harmless alias here,
            # while keeping the public tool schema canonical (path/content).
            normalized = dict(arguments)
            if "path" not in normalized:
                for alias in ("filename", "file_path"):
                    if alias in normalized:
                        normalized["path"] = normalized.pop(alias)
                        break
            if "content" not in normalized and "code" in normalized:
                normalized["content"] = normalized.pop("code")
            if not isinstance(normalized.get("path"), str) or not isinstance(
                normalized.get("content"), str
            ):
                return {
                    "success": False,
                    "changed": False,
                    "error": (
                        "write_file requires string arguments 'path' and 'content'. "
                        "Example: {\"path\": \"detect.py\", \"content\": \"...\"}"
                    ),
                }
            return write_file(
                path=normalized["path"],
                content=normalized["content"],
            )

        if name == "run_tests":
            current_snapshot = workspace_source_snapshot()

            if (
                last_failed_snapshot is not None
                and current_snapshot == last_failed_snapshot
            ):
                return {
                    "success": False,
                    "blocked": True,
                    "error": (
                        "Tests were not executed. No readable, non-test "
                        "workspace files have changed since the previous "
                        "failed test run. Inspect and modify the implementation "
                        "before trying again."
                    ),
                }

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
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_instruction,
        },
    ]

    initial_test_snapshot = protected_file_snapshot()
    tests_passed = False
    failure_history = []
    last_failed_snapshot = None
    phase = "WORK"
    no_progress_rounds = 0
    previous_source_snapshot = workspace_source_snapshot()

    print("\n[Agent] Starting...")
    print(f"[Agent] Model: {MODEL}")
    print(f"[Agent] Workspace: {WORKSPACE}")

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n[Agent] Iteration {iteration}/{MAX_ITERATIONS}")
        print(f"[Agent] Phase: {phase}")

        # Diagnosis is a separate model call with tools disabled.
        if phase == "ANALYZE":
            latest_failure = failure_history[-1]

            diagnosis_request = (
                "The latest test run failed. Analyze the failure now.\n\n"
                "Do not write code and do not call tools in this phase.\n"
                "Return a concise but evidence-based diagnosis containing:\n"
                "1. The exact failing operation and relevant error.\n"
                "2. The most likely root cause.\n"
                "3. Evidence from the traceback and workspace context.\n"
                "4. A concrete correction plan.\n"
                "5. What you must inspect further, if anything.\n\n"
                f"Failure report:\n{latest_failure}"
            )

            messages.append({
                "role": "user",
                "content": diagnosis_request,
            })

            response = request_model(messages, allow_tools=False)
            diagnosis_message = response.choices[0].message
            diagnosis = diagnosis_message.content or (
                "The model returned an empty diagnosis. Inspect the source "
                "and traceback, then determine a different correction."
            )

            messages.append({
                "role": "assistant",
                "content": diagnosis,
            })

            print("\n[Agent] Failure diagnosis:")
            print(diagnosis[:4000])

            messages.append({
                "role": "user",
                "content": (
                    "Now enter the REPAIR phase. Use the diagnosis above as "
                    "your starting hypothesis, but verify it against the "
                    "actual source files. Inspect more files if needed, make "
                    "a meaningful implementation change, and run tests again. "
                    "Do not repeat the failed implementation."
                ),
            })

            phase = "REPAIR"
            continue

        response = request_model(messages, allow_tools=True)
        message = response.choices[0].message

        messages.append(message.model_dump(exclude_none=True))
        tool_calls = message.tool_calls or []

        if not tool_calls:
            current_protected_snapshot = protected_file_snapshot()

            if current_protected_snapshot != initial_test_snapshot:
                print("[Security Error] A protected test file changed.")
                return "Agent stopped: protected test files were modified."

            if tests_passed:
                final_answer = message.content or "Tests passed."

                print("\n========== FINAL REPORT ==========")
                print(final_answer)
                print("==================================")
                return final_answer

            if phase in {"REPAIR", "WORK"} and failure_history:
                messages.append({
                    "role": "user",
                    "content": (
                        "You have not completed the task. The latest tests "
                        "have not passed. Inspect the implementation, make a "
                        "meaningful correction, and verify it with run_tests. "
                        "Do not provide a final report yet."
                    ),
                })
                print("[Agent] No tool call received; requesting implementation action.")
                no_progress_rounds += 1
            else:
                messages.append({
                    "role": "user",
                    "content": (
                        "No successful test run has been recorded. Inspect "
                        "the workspace, implement the requested functionality, "
                        "and call run_tests."
                    ),
                })
                no_progress_rounds += 1

        else:
            repair_write_changed = False
            for tool_call in tool_calls:
                tool_name = tool_call.function.name

                try:
                    arguments = json.loads(tool_call.function.arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                except (json.JSONDecodeError, TypeError, ValueError):
                    arguments = {}

                print(f"[Tool] Executing: {tool_name}")

                result = execute_tool(
                    tool_name,
                    arguments,
                    last_failed_snapshot=last_failed_snapshot,
                )

                if tool_name == "write_file" and result.get("changed"):
                    repair_write_changed = True
                    tests_passed = False
                    phase = "REPAIR"

                if tool_name == "run_tests":
                    if result.get("blocked"):
                        print("[Agent] Test execution blocked: no source changes.")
                    elif result.get("success"):
                        tests_passed = True
                        last_failed_snapshot = None
                        phase = "VERIFY"
                        print("[Agent] Tests passed.")
                    elif "returncode" in result:
                        tests_passed = False
                        failure_report = (
                            f"Failure #{len(failure_history) + 1}\n"
                            f"Return code: {result.get('returncode')}\n"
                            f"STDOUT:\n{result.get('stdout', '')}\n"
                            f"STDERR:\n{result.get('stderr', '')}"
                        )
                        failure_history.append(failure_report)
                        last_failed_snapshot = workspace_source_snapshot()
                        phase = "ANALYZE"
                        print(
                            f"[Agent] Test failure recorded. "
                            f"Total failures: {len(failure_history)}"
                        )

                print(
                    "[Tool] Result:",
                    json.dumps(result, ensure_ascii=False)[:2000],
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })

            # A repair round is not complete unless the agent actually changes
            # an implementation file. Reading/listing files is not progress.
            if phase == "REPAIR" and failure_history and not repair_write_changed:
                print(
                    "[Agent] REPAIR produced no write_file call; "
                    "requesting an implementation change."
                )
                messages.append({
                    "role": "user",
                    "content": (
                        "REPAIR REQUIREMENT: You have not changed the implementation. "
                        "Do not call list_files, read_file, or run_tests again yet. "
                        "Use the already supplied traceback and source context, then "
                        "call write_file to replace the faulty implementation with "
                        "a corrected one. The next test run is allowed only after "
                        "write_file returns changed=true."
                    ),
                })

        current_protected_snapshot = protected_file_snapshot()
        if current_protected_snapshot != initial_test_snapshot:
            print("[Security Error] A protected test file changed.")
            return "Agent stopped: protected test files were modified."

        current_source_snapshot = workspace_source_snapshot()
        if current_source_snapshot != previous_source_snapshot:
            no_progress_rounds = 0
            previous_source_snapshot = current_source_snapshot
        elif not tool_calls or all(
            call.function.name in {"list_files", "read_file", "run_tests"}
            for call in tool_calls
        ):
            no_progress_rounds += 1

        if no_progress_rounds >= MAX_NO_PROGRESS_ROUNDS:
            print("[Agent] Stopping after repeated rounds without source changes.")
            return (
                "Agent stopped because it made no implementation progress "
                "for too many consecutive rounds."
            )

        if phase == "VERIFY" and tests_passed:
            messages.append({
                "role": "user",
                "content": (
                    "The latest run_tests call succeeded. Do not modify files. "
                    "Provide the final report based only on the actual tool results."
                ),
            })
            phase = "FINALIZE"

    print("\n[Agent] Maximum iterations reached.")
    return "Agent stopped because the iteration limit was reached."


# ============================================================
# MAIN
# ============================================================

def main():
    global WORKSPACE

    parser = argparse.ArgumentParser(
        description="Autonomous coding agent powered by an OpenAI-compatible LLM."
    )

    parser.add_argument(
        "--workspace",
        default=str(PROJECT_ROOT / "workspace"),
        help="Path to the workspace directory.",
    )

    parser.add_argument(
        "instruction",
        nargs="*",
        help="Natural-language coding instruction.",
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
