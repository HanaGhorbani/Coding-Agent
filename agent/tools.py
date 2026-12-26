import re
from pathlib import Path

from agent.context import clip
from agent.sandbox import SandboxError
from agent.sandbox import run_tests as sandbox_run_tests

ALLOWED_WRITE = {"detect.py"}          
SKIP = {"__pycache__", ".pytest_cache", "images"}


class CodingToolbox:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _safe(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("path is outside the workspace")
        return p

    def read_file(self, path: str) -> str:
        try:
            return clip(self._safe(path).read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            return "error: binary file, cannot be read as text"
        except Exception as e:
            return f"error: {e}"

    def write_file(self, path: str, content: str) -> str:
        try:
            p = self._safe(path)
            if p.relative_to(self.root).as_posix() not in ALLOWED_WRITE:
                return ("refused: only detect.py may be created or edited. "
                        "Test files and config files are read-only.")
            p.write_text(content, encoding="utf-8")
            return f"written: {path} ({len(content)} chars)"
        except Exception as e:
            return f"error: {e}"

    def grep(self, pattern: str, path: str = ".") -> str:
        try:
            base = self._safe(path)
            rx = re.compile(pattern)
        except Exception as e:
            return f"error: {e}"
        hits = []
        files = [base] if base.is_file() else sorted(base.rglob("*.py"))
        for f in files:
            if any(part in SKIP for part in f.parts):
                continue
            try:
                for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f.relative_to(self.root).as_posix()}:{n}: {line.strip()}")
                        if len(hits) >= 50:
                            return "\n".join(hits) + "\n... (max 50 hits)"
            except UnicodeDecodeError:
                continue
        return "\n".join(hits) or "no matches"

    def run_tests(self) -> str:
        try:
            r = sandbox_run_tests(self.root)
        except SandboxError as e:
            return f"error: {e}"
        return clip(r["stdout"] + r["stderr"], limit=3000)

    def write_todos(self, todos: list[str], done: list[int] | None = None) -> str:
        done = done or []
        lines = [f"[{'x' if i in done else ' '}] {i}. {t}" for i, t in enumerate(todos)]
        return "Current plan:\n" + "\n".join(lines)