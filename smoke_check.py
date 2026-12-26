import shutil
from pathlib import Path

from agent.sandbox import run_tests

src = Path("fixtures/yolo-task")
tmp = Path("tmp_check")
shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(src, tmp)

# detect.py مرجع، فقط برای چک سالم بودن محیط (به agent داده نمی‌شود)
(tmp / "detect.py").write_text('''
from ultralytics import YOLO

_model = None

def detect(path_image):
    global _model
    if _model is None:
        _model = YOLO("yolov8n.pt")
    r = _model(path_image, verbose=False)[0]
    return [
        {
            "label": r.names[int(b.cls[0])],
            "confidence": float(b.conf[0]),
            "box": [float(v) for v in b.xyxy[0].tolist()],
        }
        for b in r.boxes
    ]
''', encoding="utf-8")

r = run_tests(tmp)
print("success:", r["success"], "returncode:", r["returncode"])
print(r["stdout"])
print(r["stderr"])

shutil.rmtree(tmp, ignore_errors=True)