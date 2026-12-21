"""Геометрическая регистрация кандидата в пространстве эталона."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from ..config import alignment_backend
from ..schemas import Alignment
from .types import AlignmentResult, Image


@dataclass(frozen=True)
class _Settings:
    features: int = 2500
    match: float = 0.75
    reprojection: float = 3.0
    min_points: int = 12
    step: int = 20
    window: int = 21
    reverse_error: float = 0.6
    correction: float = 6.0
    iterations: int = 50
    correlation: float = 0.85


_SETTINGS = _Settings()


def _warp(a, b, candidate, matrix, method, count=0, ratio=0.0, *, refine=False):
    """Отбрасывает вырожденные преобразования и проверяет сходство на общей области."""
    h, w = a.shape
    bh, bw = b.shape
    corners = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
    projected = cv.perspectiveTransform(corners[:, None], matrix)
    area = cv.contourArea(projected, oriented=True)
    if not cv.isContourConvex(projected) or not 0.4 < area / (h * w) < 2.5:
        return None
    mask = cv.warpPerspective(np.full_like(b, 255), matrix, (w, h))
    mask[mask < 255] = 0
    coverage = cv.countNonZero(mask) / mask.size
    if coverage < 0.55:
        return None
    aligned = cv.warpPerspective(candidate, matrix, (w, h))
    info = Alignment(method=method, status="ok", inliers=count, inlier_ratio=ratio, coverage=coverage)
    result = AlignmentResult(info, aligned, mask)
    if refine:
        result = _refine(a, candidate, matrix, result)
    valid = result.valid_mask > 0
    x = a[valid].astype(np.float32)
    y = cv.cvtColor(result.candidate, cv.COLOR_BGR2GRAY)[valid].astype(np.float32)
    x -= x.mean()
    y -= y.mean()
    # Стартовые пороги для dev. У однотонных кадров корреляция не определена.
    if min(x.std(), y.std()) < 3 or x @ y < 0.65 * np.linalg.norm(x) * np.linalg.norm(y):
        return None
    return result


def _refine(a, candidate, matrix, result):
    """Уточняет остаточные сдвиги по сетке, сохраняя исходные пиксели B для пересчёта."""
    h, w = a.shape
    gray = cv.cvtColor(result.candidate, cv.COLOR_BGR2GRAY)
    if min(h, w) < 120 or cv.mean(cv.absdiff(a, gray), result.valid_mask)[0] < 4:
        return result
    ny, nx = h // _SETTINGS.step, w // _SETTINGS.step
    y, x = np.indices((ny, nx), dtype=np.float32)
    p = np.dstack([(x + 0.5) * w / nx - 0.5, (y + 0.5) * h / ny - 0.5]).reshape(-1, 2)
    opts = {"winSize": (_SETTINGS.window, _SETTINGS.window), "maxLevel": 1}
    q, ok, _ = cv.calcOpticalFlowPyrLK(a, gray, p, None, **opts)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(gray, a, q, None, **opts)
    valid = (ok.ravel() > 0) & (reverse.ravel() > 0)
    valid &= np.linalg.norm(back - p, axis=1) < _SETTINGS.reverse_error
    valid &= np.linalg.norm(q - p, axis=1) <= _SETTINGS.correction
    interior = cv.erode(result.valid_mask, np.ones((_SETTINGS.window + 4,) * 2, np.uint8))
    valid &= interior[p[:, 1].astype(int), p[:, 0].astype(int)] > 0
    if valid.mean() < 0.15:
        return result
    # Медиана подавляет единичные движения предметов и ненадёжные измерения.
    offsets = q - p
    offsets[~valid] = 0
    field = offsets.reshape(ny, nx, 2)
    smooth = np.dstack([cv.medianBlur(field[:, :, i], 3) for i in range(2)])
    if np.max(np.abs(smooth)) < 0.2:
        return result
    coords = cv.resize(smooth, (w, h))
    coords[:, :, 0] += np.arange(w, dtype=np.float32)
    coords[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
    ok, inverse = cv.invert(matrix)
    if not ok:
        return result
    source = cv.perspectiveTransform(coords, inverse)
    mask = cv.remap(np.full(candidate.shape[:2], 255, np.uint8), source, None, cv.INTER_LINEAR)
    mask[mask < 255] = 0
    refined = cv.remap(candidate, source, None, cv.INTER_LINEAR)
    common = mask & result.valid_mask
    before = cv.mean(cv.absdiff(a, gray), common)[0]
    after = cv.mean(cv.absdiff(a, cv.cvtColor(refined, cv.COLOR_BGR2GRAY)), common)[0]
    coverage = cv.countNonZero(mask) / mask.size
    if coverage < 0.55 or after >= 0.97 * before:
        return result
    info = result.alignment.model_copy(update={"method": "orb_magsac_lk", "coverage": coverage})
    return AlignmentResult(info, refined, mask)


def align(reference: Image, candidate: Image, seed: int) -> AlignmentResult:
    """Совмещает B с A выбранным в настройках ML алгоритмом."""
    if alignment_backend() == "depth":
        from ..alignment_models import load_models
        from .depth_align import align_depth

        return align_depth(reference, candidate, seed, *load_models())
    return align_classical(reference, candidate, seed)


def align_classical(reference: Image, candidate: Image, seed: int) -> AlignmentResult:
    """Пробует выровнять кадр B относительно A и оценивает качество.

    Args:
        reference: Рабочий BGR-кадр A.
        candidate: Рабочий BGR-кадр B.
        seed: Начальное состояние для воспроизводимой регистрации.
    Returns:
        Диагностика, выровненный кадр и маска допустимой области при успехе.
    Calls:
        OpenCV ORB, MAGSAC++, проверка геометрии, ограниченное уточнение
        Лукаса — Канаде по сетке. Резервный метод — ECC.
    """
    a = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
    b = cv.cvtColor(candidate, cv.COLOR_BGR2GRAY)
    count, ratio = 0, 0.0
    if min(*a.shape, *b.shape) >= 32 and min(a.std(), b.std()) >= 3:
        orb = cv.ORB_create(nfeatures=_SETTINGS.features)
        ka, da = orb.detectAndCompute(a, None)
        kb, db = orb.detectAndCompute(b, None)
        if da is not None and db is not None and len(da) >= 2:
            pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(db, da, k=2)
            matches = sorted(
                [m for m, n in pairs if m.distance < _SETTINGS.match * n.distance], key=lambda m: m.distance
            )
            if len(matches) >= _SETTINGS.min_points:
                src = np.float32([kb[m.queryIdx].pt for m in matches])
                dst = np.float32([ka[m.trainIdx].pt for m in matches])
                cv.setRNGSeed(seed)
                matrix, keep = cv.findHomography(src, dst, cv.USAC_MAGSAC, _SETTINGS.reprojection)
                if matrix is not None and np.isfinite(matrix).all():
                    points = dst[keep.ravel() > 0]
                    count = len(points)
                    ratio = count / len(matches)
                    if (
                        count >= _SETTINGS.min_points
                        and ratio >= 0.25
                        and cv.contourArea(cv.convexHull(points)) > 0.06 * a.size
                    ):
                        result = _warp(a, b, candidate, matrix, "orb_magsac", count, ratio, refine=True)
                        if result is not None:
                            return result
        # ECC оценивает обратную карту A → B. Приводим её к общей конвенции B → A.
        if a.shape == b.shape:
            criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, _SETTINGS.iterations, 1e-5)
            try:
                score, reverse = cv.findTransformECC(
                    a, b, np.eye(2, 3, dtype=np.float32), cv.MOTION_EUCLIDEAN, criteria
                )
            except cv.error:
                score = 0.0
            if score >= _SETTINGS.correlation:
                matrix = np.vstack([cv.invertAffineTransform(reverse), [0, 0, 1]])
                result = _warp(a, b, candidate, matrix, "ecc")
                if result is not None:
                    return result
    info = Alignment(
        method="none", status="needs_manual_alignment", inliers=count, inlier_ratio=ratio, coverage=0
    )
    return AlignmentResult(info, None, None)
