"""Геометрия XFeat и Depth Anything. Все координаты карт идут из A в B."""

import cv2 as cv
import numpy as np
from scipy.interpolate import LinearNDInterpolator


def mesh(points, shape=(720, 960)):
    h, w = shape
    b, a = points
    if len(a) < 8:
        return None
    _, mask = cv.findFundamentalMat(a, b, cv.USAC_MAGSAC, 3)
    if mask is None or mask.sum() < 8:
        return None
    a, b = a[mask.ravel() > 0], b[mask.ravel() > 0]
    # Отсеиваем одиночные скачки смещения относительно соседей.
    delta = b - a
    neighbors = np.argsort(((a[:, None] - a) ** 2).sum(axis=2), axis=1)[:, 1:8]
    local = np.linalg.norm(delta[:, None] - delta[neighbors], axis=2)
    keep = (local < 50).sum(axis=1) >= 3
    if keep.sum() < 6:
        return None
    a, b = a[keep], b[keep]
    affine, _ = cv.estimateAffine2D(a, b, ransacReprojThreshold=20)
    if affine is None:
        return None
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    extra = cv.transform(corners[:, None], affine)[:, 0]
    interp = LinearNDInterpolator(np.vstack([a, corners]), np.vstack([b, extra]))
    y, x = np.mgrid[0 : h - 1 : complex(0, h // 4 + 1), 0 : w - 1 : complex(0, w // 4 + 1)]
    small = np.float32(interp(x, y))
    return cv.resize(small, (w, h), interpolation=cv.INTER_LINEAR)


def project_depth(points, z, seed=42):
    """Строит карту A → B по глубине кадра A и соответствиям XFeat."""
    b, a = points
    if len(a) < 8:
        return None
    h, w = z.shape
    cx, cy = (w - 1) / 2, (h - 1) / 2
    y, x = np.indices(z.shape, dtype=np.float32)
    best = None
    score = -1
    for f in (650, 750, 850):
        f = f * w / 960
        k = np.float64([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        xyz = np.dstack([(x - cx) / f, (y - cy) / f, np.ones_like(z)]) * z[:, :, None]
        obj = cv.remap(xyz, a[:, None].copy(), None, cv.INTER_LINEAR)[:, 0]
        cv.setRNGSeed(seed)
        ok, r, t, idx = cv.solvePnPRansac(
            obj,
            b,
            k,
            None,
            iterationsCount=500,
            reprojectionError=10,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok or len(idx) < 8:
            continue
        err = np.linalg.norm(cv.projectPoints(obj, r, t, k, None)[0][:, 0] - b, axis=1)
        quality = np.maximum(0, 1 - (err / 10) ** 2).sum()
        if quality > score:
            score = quality
            best = (xyz, r, t, k)
    if best is None:
        return None
    xyz, r, t, k = best
    projected = cv.transform(xyz, k @ np.hstack([cv.Rodrigues(r)[0], t]))
    return projected[:, :, :2] / np.maximum(1e-5, projected[:, :, 2:])


def correct(mapping, points):
    """Локальное смещение на разреженной сетке по невязкам XFeat."""
    if mapping is None:
        return mesh(points)
    b, a = points
    expected = cv.remap(mapping, a[:, None].copy(), None, cv.INTER_LINEAR)[:, 0]
    delta = b - expected
    valid = np.linalg.norm(delta, axis=1) < 32
    if valid.sum() < 6:
        return mapping
    a, delta = a[valid], delta[valid]
    h, w = mapping.shape[:2]
    y, x = np.mgrid[0:h:12, 0:w:12]
    from scipy.spatial import cKDTree

    dist, idx = cKDTree(a).query(np.stack([x + 5.5, y + 5.5], axis=2), k=6)
    offsets = delta[idx]
    median = np.median(offsets, axis=2, keepdims=True)
    dev = np.linalg.norm(offsets - median, axis=-1)
    weight = (np.exp(-dist / 30) / (1 + (dev / 6) ** 2))[:, :, :, None]
    shift = (weight * offsets).sum(axis=2) / (0.1 + weight.sum(axis=2))
    return mapping + cv.resize(np.float32(shift), (w, h), interpolation=cv.INTER_CUBIC)


def fuse(maps, a, b):
    """Выбор локальной гипотезы по нормированной корреляции на окне 31 × 31."""
    result = None
    best = None

    def avg(x):
        return cv.blur(x, (31, 31))

    x = a.astype(np.float32)
    mx = avg(x)
    vx = np.maximum(avg(x * x) - mx * mx, 0)
    for mapping in maps:
        if mapping is None:
            continue
        y = cv.remap(b, mapping, None, cv.INTER_LINEAR).astype(np.float32)
        my = avg(y)
        vy = np.maximum(avg(y * y) - my * my, 0)
        score = (avg(x * y) - mx * my) / np.sqrt((vx + 9) * (vy + 9))
        score[cv.inRange(mapping, (0, 0), (b.shape[1] - 1, b.shape[0] - 1)) == 0] = -2
        if result is None:
            result = mapping.copy()
            best = score
        else:
            improve = score > best + 0.03
            result[improve] = mapping[improve]
            best[improve] = score[improve]
    return result
