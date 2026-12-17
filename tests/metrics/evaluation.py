"""Воспроизводимая оценка Framekeep (зона: Иван). Один запуск = одна строка в experiments_log.csv.

Формат данных:
  * разметка — data/annotations/pairs.csv (описание в data/annotations/README.md);
    bbox_xywh задан в рабочем кадре эталона A шириной ANNOTATION_WIDTH;
  * предиктор получает пути кадров и возвращает словарь
      {"status": "done" | "needs_manual_alignment",
       "algo_version": str,       # необязательно, попадает в лог
       "frame_width": int,        # ширина кадра, в котором заданы bbox
       "findings": [{"bbox_xywh": [x, y, w, h], "score": float}, ...]}
    Рамки предсказаний приводятся к ширине разметки, поэтому предиктор может работать в любом разрешении.

Метрики (IoU >= iou_thr, жадное сопоставление по убыванию IoU):
  * precision = TP / (TP + FP) по ВСЕМ парам: тревога на негативной паре тоже ложная;
  * recall = TP / (TP + FN) по позитивным парам; отказ выравнивания = пропуск, отдельно align_fail_rate;
  * fp_per_negative — среднее число тревог на негативную пару (пара с scenario_ok=1 считается негативной);
  * p50/p95 — время одного вызова предиктора, мс.
Правило проекта: пороги подбираем на dev; split=test и all требуют явного --allow-test.
"""
import argparse
import csv
import importlib
import json
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOG_COLUMNS = ["date", "config", "algo_version", "split", "iou_thr", "hardware", "precision", "recall",
               "fp_per_negative", "p50_ms", "p95_ms", "notes"]
REQUIRED = ["pair_id", "scene_id", "split", "is_positive", "change_type", "frame_a", "frame_b", "bbox_xywh"]
ANNOTATION_WIDTH = 960
BBox = list[float]


@dataclass
class Pair:
    pair_id: str
    scene_id: str
    case_type: str
    is_negative: bool
    split: str
    ref_path: str
    cand_path: str
    gt_boxes: list[BBox]


@dataclass
class Prediction:
    status: str
    scale: float
    boxes: list[BBox]
    scores: list[float]
    time_ms: float | None = None


@dataclass
class Result:
    metrics: dict
    per_pair: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)


def iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    inter = max(0.0, iw) * max(0.0, ih)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_boxes(pred: list[BBox], gt: list[BBox], thr: float = 0.3):
    """Жадно по убыванию IoU. Возвращает (пары (i_pred, j_gt), несопоставленные pred, несопоставленные gt)."""
    cands = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for v, i, j in cands:
        if v < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j))
    extra_p = [i for i in range(len(pred)) if i not in used_p]
    miss_g = [j for j in range(len(gt)) if j not in used_g]
    return pairs, extra_p, miss_g


def _flag(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "да"}


def load_pairs(path: Path) -> list[Pair]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"В разметке нет колонок: {missing}")
        pairs = []
        for n, row in enumerate(reader, start=2):
            boxes = json.loads(row["bbox_xywh"] or "[]")
            if any(len(b) != 4 or b[2] <= 0 or b[3] <= 0 for b in boxes):
                raise ValueError(f"Строка {n} ({row['pair_id']}): bbox должен быть [x, y, w>0, h>0]")
            positive = str(row["is_positive"]).strip().lower()
            if positive not in {"true", "false"}:
                raise ValueError(f"Строка {n} ({row['pair_id']}): is_positive должен быть True или False")
            p = Pair(row["pair_id"], row["scene_id"], row["change_type"], positive == "false",
                     row["split"], row["frame_a"], row["frame_b"], boxes)
            if p.is_negative and boxes:
                raise ValueError(f"Строка {n} ({p.pair_id}): негативная пара не должна иметь bbox")
            if not p.is_negative and not boxes:
                raise ValueError(f"Строка {n} ({p.pair_id}): у позитивной пары нет bbox")
            pairs.append(p)
    ids = [p.pair_id for p in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("pair_id должны быть уникальны")
    return pairs


def to_prediction(raw: dict, time_ms: float | None = None) -> Prediction:
    findings = raw.get("findings", []) if raw.get("status") == "done" else []
    return Prediction(raw["status"], float(ANNOTATION_WIDTH / raw["frame_width"] if findings else 1.0),
                      [list(map(float, f["bbox_xywh"])) for f in findings],
                      [float(f.get("score", 0.0)) for f in findings], time_ms)


def evaluate(pairs: list[Pair], predict, iou_thr: float = 0.3) -> Result:
    """predict(pair) -> Prediction. Не читает изображения сам."""
    TP = FP = FN = 0
    neg_alarms = n_neg = n_pos = pos_hit = align_failed = 0
    times: list[float] = []
    by_case: dict[str, list[int]] = {}
    res = Result({})
    for p in pairs:
        pred = predict(p)
        if pred.time_ms is not None:
            times.append(pred.time_ms)
        align_failed += pred.status != "done"
        boxes = [[v * pred.scale for v in b] for b in pred.boxes]  # кадр предиктора -> разметка
        gt = [] if p.is_negative else p.gt_boxes
        matched, extra_p, miss_g = match_boxes(boxes, gt, iou_thr)
        tp, fp, fn = len(matched), len(extra_p), len(miss_g)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        if p.is_negative:
            n_neg += 1
            neg_alarms += fp
        else:
            n_pos += 1
            pos_hit += tp > 0
            c = by_case.setdefault(p.case_type, [0, 0])
            c[0] += tp
            c[1] += tp + fn
        res.per_pair.append({"pair_id": p.pair_id, "case_type": p.case_type, "status": pred.status,
                             "tp": tp, "fp": fp, "fn": fn})
        base = {"pair_id": p.pair_id, "case_type": p.case_type}
        res.failures += [{**base, "kind": "FP", "bbox_xywh": boxes[i], "score": pred.scores[i]}
                         for i in extra_p]
        res.failures += [{**base, "kind": "FN", "bbox_xywh": gt[j], "align_failed": pred.status != "done"}
                         for j in miss_g]
    res.metrics = {
        "n_pairs": len(pairs), "n_positive": n_pos, "n_negative": n_neg,
        "precision": round(TP / (TP + FP), 4) if TP + FP else None,
        "recall": round(TP / (TP + FN), 4) if TP + FN else None,
        "pair_recall": round(pos_hit / n_pos, 4) if n_pos else None,
        "fp_per_negative": round(neg_alarms / n_neg, 4) if n_neg else None,
        "align_fail_rate": round(align_failed / len(pairs), 4) if pairs else None,
        "p50_ms": round(float(np.percentile(times, 50)), 1) if times else None,
        "p95_ms": round(float(np.percentile(times, 95)), 1) if times else None,
        "recall_by_case": {k: round(v[0] / v[1], 4) for k, v in by_case.items() if v[1]},
        "tp": TP, "fp": FP, "fn": FN,
    }
    return res


def append_log(path: Path, row: dict) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: ("" if row.get(k) is None else row[k]) for k in LOG_COLUMNS})


def _git_commit() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=5, check=False)
        return out.stdout.strip() or "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def _parse_params(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--allow-test", action="store_true", help="финальный test (после заморозки порогов)")
    ap.add_argument("--predictor", default="tests.metrics.baselines:e0_absdiff", help="module:function")
    ap.add_argument("--predictions", help="JSON {pair_id: prediction} вместо вызова предиктора")
    ap.add_argument("--param", action="append", default=[], help="key=value для предиктора (JSON-значение)")
    ap.add_argument("--config", required=True, help="метка эксперимента, например E0_absdiff")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", help="путь к experiments_log.csv")
    ap.add_argument("--notes", default="")
    ap.add_argument("--dump-failures", help="сохранить FP/FN в JSON для failure_cases.md")
    a = ap.parse_args(argv)
    if a.split != "dev" and not a.allow_test:
        sys.exit("split=test/all заморожен: пороги подбираем только на dev. Финальный прогон: --allow-test.")
    random.seed(a.seed)
    np.random.seed(a.seed)
    for extra in (ROOT / "ml", ROOT / "backend", ROOT):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    ann = Path(a.annotations)
    all_pairs = load_pairs(ann if ann.is_absolute() else ROOT / ann)
    pairs = [p for p in all_pairs if a.split == "all" or p.split == a.split]
    if not pairs:
        sys.exit(f"Нет пар для split={a.split}")
    if not a.predictions:
        missing = [f for p in pairs for f in (p.ref_path, p.cand_path) if not (ROOT / f).is_file()]
        if missing:
            sys.exit(f"Не найдено кадров: {len(missing)}, первый: {missing[0]}. "
                     "Распакуйте framekeep_raw.zip в корень репозитория.")
    algo = "from_file"
    if a.predictions:
        stored = json.loads(Path(a.predictions).read_text(encoding="utf-8"))

        def predict(p: Pair) -> Prediction:
            return to_prediction(stored[p.pair_id], stored[p.pair_id].get("time_ms"))
    else:
        mod, _, fn = a.predictor.partition(":")
        module = importlib.import_module(mod)
        func, params = getattr(module, fn), _parse_params(a.param)
        algo = getattr(module, "ALGO_VERSION", fn)

        def predict(p: Pair) -> Prediction:
            nonlocal algo
            t0 = time.perf_counter()
            raw = func(p.ref_path, p.cand_path, **params)
            elapsed = (time.perf_counter() - t0) * 1000
            algo = raw.get("algo_version", algo)
            return to_prediction(raw, elapsed)
    result = evaluate(pairs, predict, a.iou)
    m = result.metrics
    notes = (f"n={m['n_pairs']} pos={m['n_positive']} neg={m['n_negative']} pair_recall={m['pair_recall']} "
             f"align_fail={m['align_fail_rate']} seed={a.seed} git={_git_commit()} "
             f"params={a.param} {a.notes}").strip()
    row = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"), "config": a.config, "algo_version": algo,
        "split": a.split, "iou_thr": a.iou, "notes": notes,
        "hardware": platform.processor() or platform.machine(),
        **{k: m[k] for k in ("precision", "recall", "fp_per_negative", "p50_ms", "p95_ms")},
    }
    print(json.dumps({**row, "recall_by_case": m["recall_by_case"]}, ensure_ascii=False, indent=2))
    if a.log:
        append_log(ROOT / a.log, row)
    if a.dump_failures:
        dump = json.dumps(result.failures, ensure_ascii=False, indent=2)
        Path(a.dump_failures).write_text(dump, encoding="utf-8")
    return m


if __name__ == "__main__":
    main()
