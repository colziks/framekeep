"""E3 (эксперимент): детектор предметов как фильтр областей E2.

Идея: область, найденная по SSIM, подозрительнее, если в ней есть предмет на кадре A или на выровненном B.
Шум от света, текстур и фона предметов не содержит. Детекторы запускаются на рабочих кадрах пайплайна,
поэтому рамки детектора и областей лежат в одной системе координат.

Режимы:
  keep  — оставить только области, пересекающиеся с предметами;
  boost — не удалять, а повышать score (удобно для перебора top-k и min-score в tests.metrics.sweep).

Запуск (нужны ultralytics и torch; веса yolov8n.pt Ultralytics скачает сам, либо путь в YOLO_WEIGHTS):
  python -m tests.metrics.evaluation --annotations data/annotations/pairs.csv --config E3_keep \
      --predictor tests.metrics.e3:e3_keep
Лицензия Ultralytics YOLO — AGPL-3.0; для замены достаточно реализовать Detector.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from tests.metrics import adapters

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    bbox_xywh: BBox


class Detector(Protocol):
    def detect(self, image) -> list[Detection]: ...


class YoloDetector:
    """YOLOv8 через ultralytics; импорт отложен, чтобы базовый режим не требовал torch."""

    def __init__(self, weights: str | None = None, conf: float = 0.25) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights or os.getenv("YOLO_WEIGHTS", "yolov8n.pt"))
        self.conf = conf

    def detect(self, image) -> list[Detection]:
        out = []
        for r in self.model.predict(image, conf=self.conf, verbose=False):
            for box, score, cls in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist(),
                                       strict=True):
                cx, cy, w, h = box
                out.append(Detection(r.names[int(cls)], float(score), (cx - w / 2, cy - h / 2, w, h)))
        return out


def coverage(finding: BBox, detections: list[Detection]) -> float:
    """Максимальная доля площади области, лежащая внутри одного предмета (0..1)."""
    fx, fy, fw, fh = finding
    area = fw * fh
    best = 0.0
    for d in detections:
        x, y, w, h = d.bbox_xywh
        ix = max(0.0, min(fx + fw, x + w) - max(fx, x))
        iy = max(0.0, min(fy + fh, y + h) - max(fy, y))
        best = max(best, ix * iy / area if area else 0.0)
    return best


def apply_filter(findings: list[dict], detections: list[Detection], frame_area: float, mode: str = "keep",
                 min_coverage: float = 0.3, max_object_frac: float = 0.4, boost: float = 0.3) -> list[dict]:
    """Предметы больше max_object_frac кадра (кровать, диван, стол) игнорируются: они «поглощают» любой шум."""
    objects = [d for d in detections if d.bbox_xywh[2] * d.bbox_xywh[3] <= max_object_frac * frame_area]
    result = []
    for f in findings:
        c = coverage(tuple(f["bbox_xywh"]), objects)
        if mode == "keep":
            if c >= min_coverage:
                result.append(f)
        else:
            result.append({**f, "score": min(1.0, f["score"] + boost * c)})
    return result


_detector: Detector | None = None


def get_detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = YoloDetector()
    return _detector


def _run(ref_path: str, cand_path: str, mode: str, detector: Detector | None = None, work_width: int = 960,
         seed: int = 42, **kw) -> dict:
    from ml_app.cv import pipeline

    result = pipeline.compare(adapters._read(ref_path), adapters._read(cand_path), work_width, "classical", seed)
    raw = adapters.result_to_raw(result)
    if result.status != "done":
        return raw
    det = detector or get_detector()
    ref, cand = result.images["reference"], result.images["candidate"]
    detections = det.detect(ref) + det.detect(cand)
    raw["algo_version"] = f"{raw['algo_version']}+e3-{mode}"
    raw["findings"] = apply_filter(raw["findings"], detections, ref.shape[0] * ref.shape[1], mode, **kw)
    return raw


def e3_keep(ref_path: str, cand_path: str) -> dict:
    return _run(ref_path, cand_path, "keep")


def e3_boost(ref_path: str, cand_path: str) -> dict:
    return _run(ref_path, cand_path, "boost")
