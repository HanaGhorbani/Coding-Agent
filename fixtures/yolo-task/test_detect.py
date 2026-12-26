from pathlib import Path

import pytest
from PIL import Image

from detect import detect

IMAGE = Path(__file__).parent / "images" / "street.jpg"


@pytest.fixture(scope="module")
def result():
    return detect(str(IMAGE))


def test_returns_nonempty_list_of_dicts(result):
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(d, dict) for d in result)


def test_required_keys(result):
    for d in result:
        assert {"label", "confidence", "box"} <= set(d.keys())


def test_label_is_string(result):
    for d in result:
        assert isinstance(d["label"], str) and d["label"]


def test_confidence_is_float_between_0_and_1(result):
    for d in result:
        assert isinstance(d["confidence"], float)
        assert 0.0 <= d["confidence"] <= 1.0


def test_box_format_and_bounds(result):
    w, h = Image.open(IMAGE).size
    for d in result:
        box = d["box"]
        assert isinstance(box, list) and len(box) == 4
        assert all(isinstance(v, (int, float)) for v in box)
        x1, y1, x2, y2 = box
        assert 0 <= x1 < x2 <= w
        assert 0 <= y1 < y2 <= h


def test_detects_a_person(result):
    labels = {d["label"] for d in result}
    assert "person" in labels