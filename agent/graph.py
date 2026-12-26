
import os
import sys
import time
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_mcp_adapters.client import MultiServerMCPClient

from agent.verify import verify
from agent.workspace import original_test_hash


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MCP_SERVER = PROJECT_ROOT / "agent" / "mcp_server.py"

MAX_ATTEMPTS = 3

SYSTEM_PROMPT = """
You are a coding agent responsible for implementing a YOLO object
detection function.

Your task:
Implement detect.py in the provided workspace.

Requirements:
1. Inspect the workspace and test_detect.py before coding.
2. Use the local YOLOv8 model weights: yolov8n.pt.
3. Import YOLO from ultralytics.
4. Implement a top-level function named detect(image_path).
5. Do not run inference when the module is imported.
6. Resolve model weights relative to detect.py.
7. Return a list of dictionaries.
8. Each dictionary must contain:
   - label: non-empty string
   - confidence: float between 0 and 1
   - box: list of four coordinates [x1, y1, x2, y2]
9. Coordinates must be valid image coordinates.
10. Do not hardcode detection results or labels.
11. Only modify detect.py.
12. Use write_file with exact arguments:
    path and content.
13. Run tests after implementing or changing detect.py.
14. If tests fail, inspect the errors and fix the implementation.
15. Do not modify test_detect.py or other protected files.
16. Finish only after the tests pass.
"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    workspace: str
    original_hash: str
    attempt: int
    plan: list[str]
    verified: bool
    verification_problems: list[str]
    final_message: str


def get_model() -> ChatOpenAI:
    load_dotenv(PROJECT_ROOT / ".env", override=True)

    required = [
        "MODEL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
    ]

    missing = [
        key for key in required
        if not os.environ.get(key)
    ]

    if missing:
        raise RuntimeError(
            f"Missing environment variables: {missing}"
        )

    base_url = os.environ["OPENAI_BASE_URL"].replace(
        "localhost",
        "127.0.0.1",
    )

    print(
        f"[MODEL] Connecting to {base_url}",
        flush=True,
    )

    return ChatOpenAI(
        model=os.environ["MODEL"],
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=base_url,
        temperature=0,
        timeout=600,
        max_retries=0,
    )


async def create_mcp_tools(workspace: Path):
    print("[MCP] Starting MCP server...", flush=True)

    client = MultiServerMCPClient(
        {
            "coding": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [
                    str(MCP_SERVER),
                    str(workspace.resolve()),
                ],
                "cwd": str(PROJECT_ROOT),
            }
        }
    )

    tools = await client.get_tools(server_name="coding")

    tool_names = [tool.name for tool in tools]

    print(
        f"[MCP] Available tools: {tool_names}",
        flush=True,
    )

    required_tools = {
        "read_file",
        "write_file",
        "grep",
        "run_tests",
        "write_todos",
    }

    missing = required_tools - set(tool_names)

    if missing:
        raise RuntimeError(
            f"Missing MCP tools: {sorted(missing)}"
        )

    return client, tools


async def plan_node(state: AgentState, todos_tool) -> dict:
    start = time.perf_counter()

    print(
        "[PLAN] Creating implementation plan...",
        flush=True,
    )

    plan = [
        "Inspect workspace files and original tests.",
        "Inspect YOLO model weights and image assets.",
        "Implement detect.py using local YOLO weights.",
        "Run tests and fix implementation errors.",
    ]

    await todos_tool.ainvoke(
        {
            "todos": plan,
            "done": [],
        }
    )

    plan_text = "\n".join(
        f"{index + 1}. {step}"
        for index, step in enumerate(plan)
    )

    elapsed = time.perf_counter() - start

    print(
        f"[PLAN] Plan registered successfully.",
        flush=True,
    )

    print(
        f"[TIMER] PLAN: {elapsed:.2f} seconds",
        flush=True,
    )

    return {
        "plan": plan,
        "messages": [
            AIMessage(
                content="Implementation plan:\n" + plan_text
            )
        ],
    }


def make_execute_node(tools):
    model = get_model().bind_tools(tools)

    async def execute_node(state: AgentState) -> dict:
        print(
            f"[EXECUTE] Starting attempt "
            f"{state['attempt']}/{MAX_ATTEMPTS}...",
            flush=True,
        )

        node_start = time.perf_counter()

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        if state["attempt"] > 1:
            problems = "\n".join(
                state["verification_problems"]
            )

            messages.append(
                HumanMessage(
                    content=(
                        "The previous implementation did not pass "
                        "independent verification.\n"
                        f"Problems:\n{problems}\n"
                        "Inspect the current workspace, fix the "
                        "implementation, and run the tests again."
                    )
                )
            )

        try:
            model_start = time.perf_counter()

            response = await model.ainvoke(messages)

            model_elapsed = (
                time.perf_counter() - model_start
            )

            node_elapsed = (
                time.perf_counter() - node_start
            )

            print(
                f"[TIMER] LLM response: "
                f"{model_elapsed:.2f} seconds",
                flush=True,
            )

            print(
                f"[TIMER] EXECUTE node: "
                f"{node_elapsed:.2f} seconds",
                flush=True,
            )

            print(
                "[EXECUTE] Model response received.",
                flush=True,
            )

            return {
                "messages": [response]
            }

        except Exception as exc:
            print(
                f"[EXECUTE ERROR] "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            raise

    return execute_node


async def verify_node(state: AgentState) -> dict:
    start = time.perf_counter()

    print(
        "[VERIFY] Running independent verification...",
        flush=True,
    )

    workspace = Path(state["workspace"])

    ok, problems = verify(
        workspace,
        state["original_hash"],
    )

    elapsed = time.perf_counter() - start

    if ok:
        message = "Independent verification passed."
    else:
        message = (
            "Independent verification failed:\n"
            + "\n".join(problems)
        )

    print(
        f"[VERIFY] Result: {'PASSED' if ok else 'FAILED'}",
        flush=True,
    )

    print(
        f"[TIMER] VERIFY: {elapsed:.2f} seconds",
        flush=True,
    )

    return {
        "verified": ok,
        "verification_problems": problems,
        "messages": [
            AIMessage(content=message)
        ],
    }


def route_after_verify(state: AgentState) -> str:
    if state["verified"]:
        return "finalize"

    if state["attempt"] >= MAX_ATTEMPTS:
        return "finalize"

    return "retry"


async def retry_node(state: AgentState) -> dict:
    print(
        f"[RETRY] Preparing attempt "
        f"{state['attempt'] + 1}/{MAX_ATTEMPTS}...",
        flush=True,
    )

    return {
        "attempt": state["attempt"] + 1,
    }


async def finalize_node(state: AgentState) -> dict:
    if state["verified"]:
        final_message = (
            "SUCCESS: detect.py passed independent "
            "verification and the test suite."
        )

        print(
            "[FINALIZE] SUCCESS: detect.py passed "
            "independent verification and the test suite.",
            flush=True,
        )

    else:
        problems = "\n".join(
            state["verification_problems"]
        )

        final_message = (
            "FAILED: Maximum attempts reached or "
            "verification failed.\n"
            + problems
        )

        print(
            "[FINALIZE] FAILED",
            flush=True,
        )

    return {
        "final_message": final_message,
        "messages": [
            AIMessage(content=final_message)
        ],
    }


def build_graph(tools, todos_tool):
    builder = StateGraph(AgentState)

    async def plan_wrapper(state: AgentState):
        return await plan_node(state, todos_tool)

    execute_node = make_execute_node(tools)

    tool_node = ToolNode(tools)

    builder.add_node("plan", plan_wrapper)
    builder.add_node("execute", execute_node)
    builder.add_node("tools", tool_node)
    builder.add_node("verify", verify_node)
    builder.add_node("retry", retry_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "execute")

    builder.add_conditional_edges(
        "execute",
        tools_condition,
        {
            "tools": "tools",
            END: "verify",
        },
    )

    builder.add_edge("tools", "execute")

    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "retry": "retry",
            "finalize": "finalize",
        },
    )

    builder.add_edge("retry", "execute")
    builder.add_edge("finalize", END)

    return builder.compile()


async def run_graph(workspace: Path):
    total_start = time.perf_counter()

    client, tools = await create_mcp_tools(workspace)

    todos_tool = next(
        tool for tool in tools
        if tool.name == "write_todos"
    )

    graph = build_graph(tools, todos_tool)

    initial_state = {
        "messages": [
            HumanMessage(
                content=(
                    "Implement the YOLO detection task in "
                    "detect.py. Inspect the tests and workspace first."
                )
            )
        ],
        "workspace": str(workspace.resolve()),
        "original_hash": original_test_hash(),
        "attempt": 1,
        "plan": [],
        "verified": False,
        "verification_problems": [],
        "final_message": "",
    }

    print(
        "[GRAPH] Starting LangGraph...",
        flush=True,
    )

    try:
        result = await graph.ainvoke(
            initial_state,
            config={
                "recursion_limit": 50,
            },
        )

        return result

    finally:
        elapsed = time.perf_counter() - total_start

        print(
            f"[TIMER] TOTAL GRAPH: {elapsed:.2f} seconds",
            flush=True,
        )

        # Keep the MCP client alive until graph execution ends.
        _ = client
