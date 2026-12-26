import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "fixtures" / "yolo-task"
WORKSPACE = ROOT / "workspace"
TEST_NAME = "test_detect.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_workspace() -> Path:
    """Create a fresh workspace copied from the immutable fixture."""
    shutil.rmtree(WORKSPACE, ignore_errors=True)
    shutil.copytree(FIXTURE, WORKSPACE)
    leftover = WORKSPACE / "detect.py"
    if leftover.exists():
        leftover.unlink()  # the agent must create it itself
    return WORKSPACE


def original_test_hash() -> str:
    return sha256(FIXTURE / TEST_NAME)