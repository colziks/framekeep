"""Перебор top-k и минимального score на dev: предиктор запускается один раз на пару, дальше фильтруется кэш.

Пример (из корня репозитория):
  python -m tests.metrics.sweep --annotations data/annotations/pairs.csv \
      --predictor tests.metrics.adapters:pipeline_compare --out sweep_e2.csv
Строка с отметкой «+» достигает целей плана (recall >= 0.70, precision >= 0.60, не больше 0.5 ложных на
негативную пару). Лучшую конфигурацию выбирает человек, а не скрипт: на dev всего несколько негативных пар.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import sys
import time
from collections.abc import Callable
from pathlib import Path

from tests.metrics import evaluation as ev

TOP_K = (3, 5, 8, 50)
MIN_SCORE = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7)
COLUMNS = ["top_k", "min_score", "precision", "recall", "pair_recall", "fp_per_negative", "p50_ms", "targets_met"]


def meets_targets(m: dict) -> bool:
    return bool(m["precision"] and m["precision"] >= 0.6 and (m["recall"] or 0) >= 0.7
                and (m["fp_per_negative"] if m["fp_per_negative"] is not None else 0) <= 0.5)


def sweep(pairs: list[ev.Pair], predict_raw: Callable[[ev.Pair], dict], tops=TOP_K, min_scores=MIN_SCORE,
          iou_thr: float = 0.3) -> list[dict]:
    cache: dict[str, tuple[dict, float]] = {}
    for p in pairs:
        t0 = time.perf_counter()
        raw = predict_raw(p)
        cache[p.pair_id] = (raw, (time.perf_counter() - t0) * 1000)
    rows = []
    for top in tops:
        for smin in min_scores:
            def predict(p: ev.Pair, top=top, smin=smin) -> ev.Prediction:
                raw, ms = cache[p.pair_id]
                found = sorted(raw.get("findings", []), key=lambda f: -f.get("score", 0.0))
                found = [f for f in found if f.get("score", 0.0) >= smin][:top]
                return ev.to_prediction({**raw, "findings": found}, ms)
            m = ev.evaluate(pairs, predict, iou_thr).metrics
            rows.append({"top_k": top, "min_score": smin, **{k: m[k] for k in COLUMNS[2:7]},
                         "targets_met": "+" if meets_targets(m) else ""})
    return rows


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(","))


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--predictor", default="tests.metrics.adapters:pipeline_compare", help="module:function")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--top", default=",".join(map(str, TOP_K)), help="значения top-k через запятую")
    ap.add_argument("--min-score", default=",".join(map(str, MIN_SCORE)), help="значения через запятую")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--out", help="сохранить таблицу в CSV")
    a = ap.parse_args(argv)
    if a.split != "dev" and not a.allow_test:
        sys.exit("Пороги подбираем только на dev. Для test нужен --allow-test после заморозки порогов.")
    for extra in (ev.ROOT / "ml", ev.ROOT / "backend", ev.ROOT):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    ann = Path(a.annotations)
    pairs = [p for p in ev.load_pairs(ann if ann.is_absolute() else ev.ROOT / ann)
             if a.split == "all" or p.split == a.split]
    missing = [f for p in pairs for f in (p.ref_path, p.cand_path) if not (ev.ROOT / f).is_file()]
    if missing:
        sys.exit(f"Не найдено кадров: {len(missing)}, первый: {missing[0]}. Распакуйте framekeep_raw.zip.")
    mod, _, fn = a.predictor.partition(":")
    func = getattr(importlib.import_module(mod), fn)
    rows = sweep(pairs, lambda p: func(p.ref_path, p.cand_path), tuple(int(x) for x in a.top.split(",")),
                 _floats(a.min_score), a.iou)
    print("  ".join(f"{c:>15}" for c in COLUMNS))
    for r in rows:
        print("  ".join(f"{'' if r[c] is None else r[c]!s:>15}" for c in COLUMNS))
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
