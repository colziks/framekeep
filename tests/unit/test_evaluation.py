import csv
import json
from types import SimpleNamespace

import numpy as np
from ml_app.cv import align

from tests.fixtures.synthetic import write_png
from tests.metrics import adapters, baselines
from tests.metrics import evaluation as ev


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ev.REQUIRED)
        w.writeheader()
        w.writerows(rows)


def _row(pid, positive, ref="a", cand="b", boxes="[]"):
    return {"pair_id": pid, "scene_id": "s", "split": "dev", "is_positive": str(positive),
            "change_type": "move" if positive else "none", "frame_a": ref, "frame_b": cand,
            "bbox_xywh": boxes}


def _pair(pid, boxes, neg=False):
    return ev.Pair(pid, "s", "move", neg, "dev", "a", "b", boxes)


def _pred(boxes=(), scale=1.0, status="done", t=10.0):
    return ev.Prediction(status, scale, [list(b) for b in boxes], [0.5] * len(boxes), t)


def test_iou_identical_and_disjoint():
    assert ev.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert ev.iou([0, 0, 10, 10], [50, 50, 5, 5]) == 0.0


def test_match_is_one_to_one():
    pairs, extra_p, miss_g = ev.match_boxes([[0, 0, 10, 10], [1, 1, 10, 10]], [[0, 0, 10, 10]], 0.3)
    assert len(pairs) == 1 and len(extra_p) == 1 and miss_g == []


def test_perfect_prediction():
    pairs = [_pair("p1", [[10, 10, 50, 50]]), _pair("n1", [], neg=True)]
    preds = {"p1": _pred([[10, 10, 50, 50]]), "n1": _pred()}
    m = ev.evaluate(pairs, lambda p: preds[p.pair_id]).metrics
    assert (m["precision"], m["recall"], m["fp_per_negative"]) == (1.0, 1.0, 0.0)


def test_alarm_on_negative_hurts_precision_not_recall():
    pairs = [_pair("p1", [[10, 10, 50, 50]]), _pair("n1", [], neg=True)]
    preds = {"p1": _pred([[10, 10, 50, 50]]), "n1": _pred([[0, 0, 20, 20], [100, 100, 20, 20]])}
    m = ev.evaluate(pairs, lambda p: preds[p.pair_id]).metrics
    assert m["recall"] == 1.0 and m["fp_per_negative"] == 2.0 and m["precision"] == round(1 / 3, 4)


def test_alignment_failure_counts_as_miss():
    r = ev.evaluate([_pair("p1", [[10, 10, 50, 50]])], lambda p: _pred(status="needs_manual_alignment"))
    assert r.metrics["recall"] == 0.0 and r.metrics["align_fail_rate"] == 1.0
    assert r.failures[0]["kind"] == "FN" and r.failures[0]["align_failed"]


def test_prediction_scaled_to_annotation_width():
    raw = {"status": "done", "frame_width": 480, "findings": [{"bbox_xywh": [100, 100, 50, 50]}]}
    r = ev.evaluate([_pair("p1", [[200, 200, 100, 100]])], lambda p: ev.to_prediction(raw))
    assert r.metrics["recall"] == 1.0


def test_load_pairs_rejects_bad_annotations(tmp_path):
    f = tmp_path / "a.csv"
    for row, text in ((_row("p", False, boxes="[[1,1,5,5]]"), "негативная"), (_row("p", True), "нет bbox")):
        _write_csv(f, [row])
        try:
            ev.load_pairs(f)
            raise AssertionError("ожидали ValueError")
        except ValueError as e:
            assert text in str(e)


def test_repository_annotations_format(tmp_path):
    f = tmp_path / "a.csv"
    _write_csv(f, [_row("p", True, boxes="[[54, 309, 321, 70]]"), _row("n", False)])
    p, n = ev.load_pairs(f)
    assert (p.is_negative, n.is_negative, p.case_type) == (False, True, "move")


def test_test_split_is_guarded(tmp_path):
    f = tmp_path / "a.csv"
    _write_csv(f, [])
    try:
        ev.main(["--annotations", str(f), "--split", "test", "--config", "x"])
        raise AssertionError("ожидали SystemExit")
    except SystemExit as e:
        assert "заморожен" in str(e)


def test_end_to_end_e0_and_log(tmp_path):
    box_a, box_b = (100, 300, 80, 60), (600, 300, 80, 60)
    ref = write_png(tmp_path / "ref.png", [box_a])
    cand = write_png(tmp_path / "cand.png", [box_b])
    same = write_png(tmp_path / "same.png", [box_a])
    ann, log = tmp_path / "pairs.csv", tmp_path / "log.csv"
    _write_csv(ann, [
        _row("p1", True, ref, cand, json.dumps([list(box_a), list(box_b)])),
        _row("n1", False, ref, same),
    ])
    args = ["--annotations", str(ann), "--config", "E0_test", "--log", str(log)]
    m = ev.main(args)
    assert m["recall"] == 1.0 and m["fp_per_negative"] == 0.0 and m["p50_ms"] is not None
    ev.main(args)  # второй прогон: заголовок не дублируется
    with open(log, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ev.LOG_COLUMNS and len(rows) == 3


def test_adapter_passes_frame_width():
    finding = SimpleNamespace(bbox_xywh=(10, 20, 30, 40), score=0.8)
    result = SimpleNamespace(status="done", algo_version="v1", findings=[finding],
                             coordinate_space=SimpleNamespace(width=960))
    raw = adapters.result_to_raw(result)
    assert raw["frame_width"] == 960
    assert raw["findings"] == [{"bbox_xywh": [10, 20, 30, 40], "score": 0.8}]


def test_e1_uses_aligned_frame(tmp_path, monkeypatch):
    ref = write_png(tmp_path / "ref.png", [(100, 300, 80, 60)])
    cand = write_png(tmp_path / "cand.png", [(600, 300, 80, 60)])

    def perfect(a, b, seed):
        return SimpleNamespace(alignment=SimpleNamespace(status="ok"), candidate=a.copy(),
                               valid_mask=np.full(a.shape[:2], 255, np.uint8))

    monkeypatch.setattr(align, "align", perfect)
    assert baselines.e1_align_absdiff(ref, cand)["findings"] == []


def test_algo_version_from_predictor_goes_to_log(tmp_path, monkeypatch):
    (tmp_path / "fake_predictor.py").write_text(
        "def predict(ref, cand):\n"
        "    return {'status': 'done', 'algo_version': 'fake-9', 'frame_width': 960, 'findings': []}\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    ann, log = tmp_path / "pairs.csv", tmp_path / "log.csv"
    frame = write_png(tmp_path / "a.png", [])
    _write_csv(ann, [_row("n1", False, frame, frame)])
    ev.main(["--annotations", str(ann), "--config", "fake", "--predictor", "fake_predictor:predict",
             "--log", str(log)])
    with open(log, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["algo_version"] == "fake-9"


def test_read_works_with_non_ascii_path(tmp_path):
    import cv2
    import numpy as np

    folder = tmp_path / "Рабочий стол"
    folder.mkdir()
    _, buf = cv2.imencode(".png", np.full((20, 30, 3), 7, np.uint8))
    (folder / "кадр.png").write_bytes(buf.tobytes())
    assert adapters._read(str(folder / "кадр.png")).shape == (20, 30, 3)
    try:
        adapters._read(str(folder / "нет.png"))
        raise AssertionError("ожидали FileNotFoundError")
    except FileNotFoundError:
        pass
