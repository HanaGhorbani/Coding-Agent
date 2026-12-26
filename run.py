
import argparse
import asyncio
import shutil
import sys
import time
from pathlib import Path

from agent.graph import run_graph
from agent.workspace import ROOT, prepare_workspace


def message_text(message) -> str:
    content = getattr(message, "content", "")

    if isinstance(content, str):
        return content

    return str(content)


async def main() -> bool:
    parser = argparse.ArgumentParser(
        description="Run the LangGraph YOLO coding agent."
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        help="Use an existing workspace instead of creating a fresh one.",
    )
    args = parser.parse_args()

    if args.workspace:
        workspace = args.workspace.resolve()
        if not workspace.is_dir():
            print(f"Workspace does not exist: {workspace}")
            return False
    else:
        workspace = prepare_workspace()

    print("=" * 60)
    print("YOLO CODING AGENT")
    print("=" * 60)
    print(f"Workspace: {workspace}")
    print("Starting LangGraph execution...\n")

    start_time = time.time()

    try:
        result = await run_graph(workspace)
    except Exception as exc:
        print("\nAGENT ERROR")
        print(f"{type(exc).__name__}: {exc}")
        return False

    elapsed = time.time() - start_time

    messages = result.get("messages", [])
    plan = result.get("plan", [])
    verified = result.get("verified", False)
    final_message = result.get("final_message", "No final message.")

    print("\n===== PLAN =====")
    for index, step in enumerate(plan, start=1):
        print(f"{index}. {step}")

    print("\n===== TRACE =====")
    for index, message in enumerate(messages, start=1):
        role = type(message).__name__
        content = message_text(message)

        if content.strip():
            print(f"\n[{index}] {role}")
            print(content[:4000])

        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            for tool_call in tool_calls:
                print(
                    "Tool call:",
                    tool_call.get("name"),
                    tool_call.get("args"),
                )

    results_dir = ROOT / "evals" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    detect_file = workspace / "detect.py"
    if detect_file.is_file():
        shutil.copy2(
            detect_file,
            results_dir / "last_detect.py",
        )

    trace_file = results_dir / "last_trace.txt"
    trace_file.write_text(
        "\n\n".join(
            f"{type(message).__name__}:\n{message_text(message)}"
            for message in messages
        ),
        encoding="utf-8",
    )

    print("\n===== FINAL REPORT =====")
    print("Verified:", verified)
    print("Attempts:", result.get("attempt", 0))
    print("Elapsed time:", f"{elapsed:.2f} seconds")
    print("Final result:", final_message)
    print("Trace saved to:", trace_file)

    return bool(verified)


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
