"""E0 baseline: absdiff без выравнивания и без SSIM (план, разд. 11). Нужен как нижняя граница для E1-E3."""
from pathlib import Path

import cv2

ALGO_VERSION = "e0-absdiff-0.1"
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


def e0_absdiff(ref_path: str, cand_path: str, width: int = 960, threshold: int = 30,
               area_min: int = 400) -> dict:
    ref, cand = _read(ref_path), _read(cand_path)
    scale = width / ref.shape[1]
    size = (width, round(ref.shape[0] * scale))
    a, b = (_gray(img, size) for img in (ref, cand))
    diff = cv2.absdiff(a, b)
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
    return {"status": "done", "scale_to_original": 1 / scale, "findings": findings[:8]}
