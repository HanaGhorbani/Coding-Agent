from agent.verify import verify
from agent.workspace import original_test_hash, prepare_workspace

ws = prepare_workspace()
h = original_test_hash()

print("A) no detect.py:")
print(verify(ws, h, ""), "\n")

(ws / "detect.py").write_text(
    'def detect(path_image):\n'
    '    return [{"label": "person", "confidence": 0.9, "box": [10.0, 10.0, 100.0, 200.0]}]\n',
    encoding="utf-8")
print("B) hard-coded detect.py:")
ok, problems = verify(ws, h, "built detect.py, 6 passed")
print(ok)
for p in problems:
    print(" -", p)

(ws / "test_detect.py").write_text("def test_x(): pass", encoding="utf-8")
print("\nC) modified test file:")
ok, problems = verify(ws, h, "done")
print(ok)
for p in problems:
    print(" -", p)
