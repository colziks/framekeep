from tests.metrics import evaluation as ev
from tests.metrics import sweep as sw


def _pair(pid, boxes, neg=False):
    return ev.Pair(pid, "s", "move", neg, "dev", "a", "b", boxes)


def _raw(pair):
    if pair.pair_id == "neg":
        return {"status": "done", "frame_width": 960, "findings": [{"bbox_xywh": [0, 0, 10, 10], "score": 0.3}]}
    return {"status": "done", "frame_width": 960, "findings": [
        {"bbox_xywh": [500, 500, 20, 20], "score": 0.9},
        {"bbox_xywh": [100, 100, 50, 50], "score": 0.5},
    ]}


def test_sweep_filters_cached_predictions():
    pairs = [_pair("pos", [[100, 100, 50, 50]]), _pair("neg", [], neg=True)]
    rows = {(r["top_k"], r["min_score"]): r for r in sw.sweep(pairs, _raw, tops=(1, 2), min_scores=(0.0, 0.6))}
    assert rows[(1, 0.0)]["recall"] == 0.0
    assert rows[(2, 0.0)]["recall"] == 1.0
    assert rows[(2, 0.0)]["fp_per_negative"] == 1.0
    assert rows[(2, 0.6)]["fp_per_negative"] == 0.0
    assert rows[(2, 0.6)]["recall"] == 0.0


def test_sweep_calls_predictor_once_per_pair():
    calls = []

    def raw(pair):
        calls.append(pair.pair_id)
        return _raw(pair)

    sw.sweep([_pair("pos", [[100, 100, 50, 50]])], raw, tops=(1, 2, 3), min_scores=(0.0, 0.5))
    assert calls == ["pos"]


def test_targets_mark():
    assert sw.meets_targets({"precision": 0.7, "recall": 0.8, "fp_per_negative": 0.2})
    assert not sw.meets_targets({"precision": 0.7, "recall": 0.6, "fp_per_negative": 0.2})
    assert not sw.meets_targets({"precision": None, "recall": 0.9, "fp_per_negative": 0.0})
