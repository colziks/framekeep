import csv
import json
from types import SimpleNamespace

from tests.fixtures.synthetic import write_png
from tests.metrics import adapters
from tests.metrics import evaluation as ev


def _write_csv(path, rows):
    cols = ["pair_id", "scene_id", "case_type", "is_negative", "split", "ref_path", "cand_path", "bbox_xywh",
            "difficulty", "scenario_ok"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({"difficulty": "easy", "scenario_ok": 0, **r})


def _pair(pid, boxes, neg=False, **kw):
    return ev.Pair(pid, "s", "moved", neg, "dev", "a", "b", boxes, **kw)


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


def test_prediction_scaled_to_original_coordinates():
    r = ev.evaluate([_pair("p1", [[200, 200, 100, 100]])], lambda p: _pred([[100, 100, 50, 50]], scale=2.0))
    assert r.metrics["recall"] == 1.0


def test_scenario_ok_pair_is_treated_as_negative():
    r = ev.evaluate([_pair("s1", [], scenario_ok=True)], lambda p: _pred([[0, 0, 10, 10]]))
    assert r.metrics["fp_per_negative"] == 1.0 and r.metrics["n_negative"] == 1


def test_load_pairs_rejects_bad_annotations(tmp_path):
    f = tmp_path / "a.csv"
    base = {"pair_id": "p", "scene_id": "s", "case_type": "moved", "split": "dev",
            "ref_path": "a", "cand_path": "b"}
    _write_csv(f, [{**base, "is_negative": 1, "bbox_xywh": "[[1,1,5,5]]"}])
    try:
        ev.load_pairs(f)
        raise AssertionError("ожидали ValueError")
    except ValueError as e:
        assert "негативная" in str(e)
    _write_csv(f, [{**base, "is_negative": 0, "bbox_xywh": "[]"}])
    try:
        ev.load_pairs(f)
        raise AssertionError("ожидали ValueError")
    except ValueError as e:
        assert "нет bbox" in str(e)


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
    base = {"scene_id": "s", "case_type": "moved", "split": "dev"}
    ann, log = tmp_path / "pairs.csv", tmp_path / "log.csv"
    _write_csv(ann, [
        {**base, "pair_id": "p1", "is_negative": 0, "ref_path": ref, "cand_path": cand,
         "bbox_xywh": json.dumps([list(box_a), list(box_b)])},
        {**base, "pair_id": "n1", "is_negative": 1, "ref_path": ref, "cand_path": same, "bbox_xywh": "[]"},
    ])
    args = ["--annotations", str(ann), "--config", "E0_test", "--log", str(log)]
    m = ev.main(args)
    assert m["recall"] == 1.0 and m["fp_per_negative"] == 0.0 and m["p50_ms"] is not None
    ev.main(args)  # второй прогон: заголовок не дублируется
    with open(log, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ev.LOG_COLUMNS and len(rows) == 3


def test_adapter_scale_comes_from_image_width_not_from_contract_field():
    finding = SimpleNamespace(bbox_xywh=(10, 20, 30, 40), score=0.8, type="moved", source="ssim")
    result = SimpleNamespace(status="done", algo_version="v1", findings=[finding],
                             coordinate_space=SimpleNamespace(width=960, height=540, scale_to_original=0.5))
    raw = adapters.result_to_raw(result, orig_width=1920)
    assert raw["scale_to_original"] == 2.0
    assert raw["findings"] == [{"bbox_xywh": [10, 20, 30, 40], "score": 0.8}]
    assert raw["algo_version"] == "v1"


def test_algo_version_from_predictor_goes_to_log(tmp_path, monkeypatch):
    (tmp_path / "fake_predictor.py").write_text(
        "def predict(ref, cand):\n"
        "    return {'status': 'done', 'algo_version': 'fake-9', 'scale_to_original': 1.0, 'findings': []}\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    ann, log = tmp_path / "pairs.csv", tmp_path / "log.csv"
    _write_csv(ann, [{"pair_id": "n1", "scene_id": "s", "case_type": "negative", "is_negative": 1, "split": "dev",
                      "ref_path": "a", "cand_path": "b", "bbox_xywh": "[]"}])
    ev.main(["--annotations", str(ann), "--config", "fake", "--predictor", "fake_predictor:predict",
             "--log", str(log)])
    with open(log, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["algo_version"] == "fake-9"
