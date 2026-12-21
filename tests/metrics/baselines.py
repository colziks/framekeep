"""Базовые варианты (план, разд. 11): E0 — absdiff без выравнивания, E1 — выравнивание и absdiff."""
from pathlib import Path

import cv2
import numpy as np

ALGO_VERSION = "absdiff-0.2"
ROOT = Path(__file__).resolve().parents[2]


def _read(path: str):
    p = Path(path)
    img = cv2.imread(str(p if p.is_absolute() else ROOT / p))
    if img is None:
        raise FileNotFoundError(path)
    return img


def _gray(img, size):
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def _regions(a, b, valid, threshold: int, area_min: int) -> list[dict]:
    """Общая постобработка E0 и E1, чтобы они различались только выравниванием."""
    diff = cv2.bitwise_and(cv2.absdiff(a, b), valid)
    mask = (diff > threshold).astype("uint8") * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    findings = []
    for c in contours:
        if cv2.contourArea(c) < area_min:
            continue
        x, y, w, h = cv2.boundingRect(c)
        findings.append({"bbox_xywh": [x, y, w, h], "score": float(diff[y:y + h, x:x + w].mean() / 255)})
    findings.sort(key=lambda f: f["score"], reverse=True)
    return findings[:8]


def e0_absdiff(ref_path: str, cand_path: str, width: int = 960, threshold: int = 30,
               area_min: int = 400) -> dict:
    ref, cand = _read(ref_path), _read(cand_path)
    size = (width, round(ref.shape[0] * width / ref.shape[1]))
    a, b = (_gray(img, size) for img in (ref, cand))
    valid = np.full_like(a, 255)
    return {"status": "done", "frame_width": width, "findings": _regions(a, b, valid, threshold, area_min)}


def e1_align_absdiff(ref_path: str, cand_path: str, width: int = 960, threshold: int = 30,
                     area_min: int = 400, seed: int = 42) -> dict:
    """Выравнивание берётся из ml_app.cv.align, как в пайплайне."""
    from ml_app.cv import align

    ref, cand = _read(ref_path), _read(cand_path)
    ref, cand = (
        cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        for img in (ref, cand)
    )
    result = align.align(ref, cand, seed)
    if result.alignment.status != "ok":
        return {"status": "needs_manual_alignment", "frame_width": width, "findings": []}
    size = (ref.shape[1], ref.shape[0])
    a, b = _gray(ref, size), _gray(result.candidate, size)
    valid = cv2.erode(result.valid_mask, np.ones((7, 7), np.uint8))
    return {"status": "done", "frame_width": width, "findings": _regions(a, b, valid, threshold, area_min)}
