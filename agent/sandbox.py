import subprocess
import uuid
from pathlib import Path

DOCKER_IMAGE = "yolo-sandbox"
CONTAINER_TIMEOUT = 300


class SandboxError(RuntimeError):
    """Raised when sandbox execution fails."""


def _base_command(name: str, workspace: Path) -> list[str]:
    """Isolation flags shared by every sandbox run (workspace is read-only)."""
    return [
        "docker", "run",
        "--name", name,
        "--rm",
        "--network", "none",
        "--memory", "3g",
        "--cpus", "4",
        "--pids-limit", "256",
        "--read-only",
        "--tmpfs", "/tmp:rw,size=256m",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "-v", f"{workspace}:/work:ro",
        "-w", "/work",
    ]


def _execute(command: list[str], name: str) -> dict:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True,
            timeout=CONTAINER_TIMEOUT, encoding="utf-8",
            errors="replace", check=False,
        )
        return {
            "success": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "command": command,
        }
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True,
                       text=True, check=False)
        return {
            "success": False, "returncode": -1, "stdout": "",
            "stderr": f"Execution exceeded {CONTAINER_TIMEOUT} seconds.",
            "command": command,
        }
    except FileNotFoundError as exc:
        raise SandboxError(
            "Docker CLI was not found. Check that Docker Desktop is running "
            "and Docker is available in PATH."
        ) from exc


def _workspace(workspace_dir) -> Path:
    workspace = Path(workspace_dir).resolve()
    if not workspace.is_dir():
        raise SandboxError(f"Workspace does not exist: {workspace}")
    return workspace


def run_tests(workspace_dir) -> dict:
    """Run pytest inside an isolated container (no network, read-only workspace)."""
    workspace = _workspace(workspace_dir)
    name = f"yolo-test-{uuid.uuid4().hex[:12]}"
    command = _base_command(name, workspace) + [
        DOCKER_IMAGE, "python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
    ]
    return _execute(command, name)


def run_script(workspace_dir, script: Path, args: list[str] | None = None) -> dict:
    """Run a trusted checker script (mounted read-only) against the workspace."""
    workspace = _workspace(workspace_dir)
    script = Path(script).resolve()
    name = f"yolo-check-{uuid.uuid4().hex[:12]}"
    command = _base_command(name, workspace) + [
        "-v", f"{script}:/check/{script.name}:ro",
        "-e", "PYTHONPATH=/work",
        DOCKER_IMAGE, "python", f"/check/{script.name}", *(args or []),
    ]
    return _execute(command, name)
