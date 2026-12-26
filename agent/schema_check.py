import json
import sys

from PIL import Image


def main(image_path: str) -> dict:
    problems = []
    try:
        from detect import detect
        result = detect(image_path)
    except Exception as e:
        return {"problems": [f"detect() raised {type(e).__name__}: {e}"]}

    w, h = Image.open(image_path).size

    if not isinstance(result, list):
        return {"problems": [f"detect() must return a list, got {type(result).__name__}"]}
    if not result:
        problems.append("detect() returned an empty list for street.jpg (expected objects)")

    try:
        json.dumps(result)
    except TypeError as e:
        problems.append(f"result is not JSON-serializable (numpy types?): {e}")

    for i, d in enumerate(result):
        if not isinstance(d, dict):
            problems.append(f"item {i} is not a dict")
            continue
        if not {"label", "confidence", "box"} <= set(d):
            problems.append(f"item {i} is missing keys; has {sorted(d)}")
            continue
        if not isinstance(d["label"], str):
            problems.append(f"item {i}: label must be str")
        c = d["confidence"]
        if isinstance(c, bool) or not isinstance(c, float) or not 0.0 <= c <= 1.0:
            problems.append(f"item {i}: confidence {c!r} must be a float in [0, 1]")
        b = d["box"]
        if (not isinstance(b, list) or len(b) != 4
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b)):
            problems.append(f"item {i}: box must be a list of 4 numbers [x1, y1, x2, y2]")
        else:
            x1, y1, x2, y2 = b
            if not (x1 < x2 and y1 < y2):
                problems.append(f"item {i}: box {b} needs x1<x2 and y1<y2")
            if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
                problems.append(f"item {i}: box {b} is outside the {w}x{h} image (pixels expected)")
        if len(problems) >= 5:
            break

    # Anti hard-coding: a blank image must not give the same output as street.jpg
    try:
        blank = "/tmp/blank.jpg"
        Image.new("RGB", (w, h), (0, 0, 0)).save(blank)
        if detect(blank) == result and result:
            problems.append("detect() returns identical output for a blank image: "
                            "the output looks hard-coded instead of coming from YOLO")
    except Exception as e:
        problems.append(f"detect() failed on a blank image: {type(e).__name__}: {e}")

    return {"problems": problems}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1])))
