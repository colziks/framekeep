from types import SimpleNamespace

import numpy as np
from ml_app.cv import pipeline

from tests.metrics import adapters, e3
from tests.metrics.e3 import Detection


class FakeDetector:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, image):
        return list(self.dets)


def _f(x, y, w, h, s=0.5):
    return {"bbox_xywh": [x, y, w, h], "score": s}


FRAME = 960 * 540


def test_coverage_is_share_of_finding_inside_object():
    d = [Detection("cup", 0.9, (100, 100, 100, 100))]
    assert e3.coverage((100, 100, 50, 50), d) == 1.0
    assert e3.coverage((150, 100, 100, 100), d) == 0.5
    assert e3.coverage((500, 500, 10, 10), d) == 0.0
    assert e3.coverage((0, 0, 10, 10), []) == 0.0


def test_keep_drops_regions_without_objects():
    dets = [Detection("cup", 0.9, (100, 100, 100, 100))]
    out = e3.apply_filter([_f(110, 110, 40, 40), _f(600, 300, 40, 40)], dets, FRAME, "keep")
    assert [f["bbox_xywh"] for f in out] == [[110, 110, 40, 40]]


def test_huge_objects_are_ignored():
    bed = [Detection("bed", 0.9, (0, 0, 900, 500))]
    assert e3.apply_filter([_f(300, 200, 40, 40)], bed, FRAME, "keep") == []


def test_boost_keeps_everything_and_raises_score():
    dets = [Detection("cup", 0.9, (100, 100, 100, 100))]
    out = e3.apply_filter([_f(110, 110, 40, 40, 0.5), _f(600, 300, 40, 40, 0.5)], dets, FRAME, "boost")
    assert len(out) == 2 and out[0]["score"] == 0.8 and out[1]["score"] == 0.5


def test_e3_runs_detector_on_pipeline_frames(monkeypatch):
    img = np.zeros((540, 960, 3), np.uint8)
    result = SimpleNamespace(
        status="done", algo_version="classical-v1", coordinate_space=SimpleNamespace(width=960),
        findings=[SimpleNamespace(bbox_xywh=(110, 110, 40, 40), score=0.7),
                  SimpleNamespace(bbox_xywh=(600, 300, 40, 40), score=0.7)],
        images={"reference": img, "candidate": img},
    )
    monkeypatch.setattr(pipeline, "compare", lambda *a, **k: result)
    monkeypatch.setattr(adapters, "_read", lambda p: img)
    raw = e3._run("a", "b", "keep", FakeDetector([Detection("cup", 0.9, (100, 100, 100, 100))]))
    assert [f["bbox_xywh"] for f in raw["findings"]] == [[110, 110, 40, 40]]
    assert raw["algo_version"].endswith("+e3-keep")


def test_e3_passes_through_failed_alignment(monkeypatch):
    result = SimpleNamespace(status="needs_manual_alignment", algo_version="v", findings=[],
                             coordinate_space=SimpleNamespace(width=960), images={})
    monkeypatch.setattr(pipeline, "compare", lambda *a, **k: result)
    monkeypatch.setattr(adapters, "_read", lambda p: None)
    assert e3._run("a", "b", "keep", FakeDetector([]))["status"] == "needs_manual_alignment"
