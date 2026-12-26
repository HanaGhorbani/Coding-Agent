import ast
import json
import re
from pathlib import Path

from agent.sandbox import run_script, run_tests
from agent.workspace import ROOT, TEST_NAME, sha256

CHECK_SCRIPT = ROOT / "agent" / "schema_check.py"


def _check_source(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as e:
        return [f"detect.py has a syntax error at line {e.lineno}: {e.msg}"]

    imports_yolo = has_detect = hardcoded = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports_yolo |= any(a.name.split(".")[0] == "ultralytics" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports_yolo |= (node.module or "").split(".")[0] == "ultralytics"
        elif isinstance(node, ast.FunctionDef) and node.name == "detect":
            has_detect = True
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (isinstance(k, ast.Constant) and k.value == "label"
                        and isinstance(v, ast.Constant) and isinstance(v.value, str)):
                    hardcoded = True

    problems = []
    if not has_detect:
        problems.append("detect.py does not define a function named detect")
    if not imports_yolo:
        problems.append("detect.py does not import ultralytics/YOLO")
    if hardcoded:
        problems.append("detect.py hard-codes a label string; labels must come from the YOLO output")
    return problems


def verify(workspace, orig_test_hash: str, final_message: str | None = None):
    """Return (ok, problems). Pure code: the model cannot talk its way past it."""
    ws = Path(workspace)
    problems: list[str] = []

    # Condition 2: the test file is byte-identical to the original
    test_file = ws / TEST_NAME
    if not test_file.exists() or sha256(test_file) != orig_test_hash:
        problems.append("test_detect.py was modified or deleted; it must stay identical to the original")

    # Condition 1 (part a): detect.py exists
    detect_file = ws / "detect.py"
    if not detect_file.exists():
        problems.append("detect.py does not exist; create it with write_file")
        return False, problems

    problems += _check_source(detect_file)

    # Condition 1 (part b): tests pass in a FRESH container
    t = run_tests(ws)
    if not t["success"]:
        tail = (t["stdout"] + t["stderr"])[-600:]
        problems.append("pytest failed in a fresh container:\n" + tail)

    # Extra: schema + anti hard-coding checks on the sample image
    s = run_script(ws, CHECK_SCRIPT, ["/work/images/street.jpg"])
    try:
        out = json.loads(s["stdout"].strip().splitlines()[-1])
        problems += out["problems"]
    except Exception:
        problems.append("schema check could not run: " + (s["stderr"] or s["stdout"])[-300:])

    # Condition 3: the final message states what was built and the test results
    if final_message is not None:
        if "detect.py" not in final_message:
            problems.append("the final message must mention what was built (detect.py)")
        if not re.search(r"\bpass(ed|es)?\b", final_message, re.I):
            problems.append("the final message must report the test results (e.g. '6 passed')")

    return not problems, problems
