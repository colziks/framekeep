"""Подбор порогов выделения областей E2 только на dev."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from ml.ml_app.cv import align, diff, pipeline, rank
from ml.ml_app.schemas import RawFinding
from tests.metrics import evaluation as ev
from tests.metrics.sweep import sweep

THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
AREAS = (25, 50, 100, 200, 400)


def regions(difference, valid_mask, threshold):
    """Повторяет diff.extract_regions, сохраняя площадь компоненты до фильтрации."""
    mask = (valid_mask > 0).astype(np.uint8)
    binary = (difference >= threshold).astype(np.uint8) & mask
    for op, size in ((cv2.MORPH_OPEN, 3), (cv2.MORPH_CLOSE, 5)):
        binary = cv2.morphologyEx(binary, op, np.ones((size, size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary & mask, connectivity=8)
    result = []
    for label, row in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, row)
        if area < min(AREAS):
            continue
        roi = np.s_[y:y+h, x:x+w]
        score = float(difference[roi][labels[roi] == label].mean())
        result.append((area, RawFinding(type="visual_change", bbox_xywh=(x, y, w, h),
                                        score=score, source="ssim")))
    return result


def read_frame(path: Path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(path)
    return pipeline.resize_frame(image, 960)


def variants(pair, root):
    a, b = (read_frame(root / p) for p in (pair.ref_path, pair.cand_path))
    aligned = align.align(a, b, 42)
    failed = aligned.alignment.status == "needs_manual_alignment"
    if not failed:
        difference = diff.compute_difference(a, aligned.candidate, aligned.valid_mask)
    for threshold in THRESHOLDS:
        components = [] if failed else regions(difference, aligned.valid_mask, threshold)
        for area in AREAS:
            selected = [f for size, f in components if size >= area]
            ranked = rank.rank_findings(selected, limit=pipeline.MAX_FINDINGS)
            yield (threshold, area), {
                "status": "needs_manual_alignment" if failed else "done",
                "frame_width": a.shape[1],
                "findings": [{"bbox_xywh": f.bbox_xywh, "score": f.score} for f in ranked],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ev.ROOT, help="Каталог с data/raw")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = [p for p in ev.load_pairs(ev.ROOT / "data/annotations/pairs.csv") if p.split == "dev"]
    cache = {p.pair_id: dict(variants(p, args.root)) for p in pairs}
    rows = []
    for key in next(iter(cache.values())):
        for row in sweep(pairs, lambda p, key=key: cache[p.pair_id][key],
                         min_scores=(0, .4, .5, .55, .6, .65, .7, .75, .8)):
            del row["p50_ms"]  # Измерялось только обращение к кэшу.
            rows.append(dict(threshold=key[0], min_area=key[1], **row))
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(pairs), sum(p.is_negative for p in pairs), len(rows))


if __name__ == "__main__":
    main()
