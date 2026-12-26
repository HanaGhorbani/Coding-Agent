from agent.workspace import prepare_workspace, original_test_hash, sha256, TEST_NAME
from agent.tools import CodingToolbox

ws = prepare_workspace()
tb = CodingToolbox(ws)
h = original_test_hash()

print("1) detect.py exists at start?      ", (ws / "detect.py").exists(), "(expect False)")
print("2) read test file:                 ", tb.read_file("test_detect.py")[:40].replace("\n", " "))
print("3) escape attempt:                 ", tb.read_file("../agent/sandbox.py"))
print("4) write test file:                ", tb.write_file("test_detect.py", "pass"))
print("5) write conftest:                 ", tb.write_file("conftest.py", "x=1"))
print("6) grep:                           ", tb.grep("def test_").splitlines()[0])
print("7) run_tests without detect.py:    ", tb.run_tests().splitlines()[-1])
print("8) write stub detect.py:           ", tb.write_file("detect.py", "def detect(p):\n    return []\n"))
print("9) run_tests with stub:            ", tb.run_tests().splitlines()[-1])
print("10) test hash unchanged?           ", sha256(ws / TEST_NAME) == h, "(expect True)")
print("11) todos:\n" + tb.write_todos(["read test", "write detect.py", "run tests"], done=[0]))