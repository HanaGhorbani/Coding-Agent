from pathlib import Path
from uuid import uuid4

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def clip(text: str, limit: int = 4000) -> str:
    """Truncate long output; keep the full text on disk with a pointer."""
    if len(text) <= limit:
        return text
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / f"{uuid4().hex}.txt"
    path.write_text(text, encoding="utf-8")
    return text[:limit] + f"\n... [truncated: full output in {path}]"