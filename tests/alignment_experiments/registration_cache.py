"""Кэш точек RC-3D. SIFT используется только для внешней проверки."""

import cv2 as cv
import numpy as np
from rc3d_bench import OUT, load_xfeat, matches, pairs

CACHE = OUT / "points"


def controls(a, b, ma, mb):
    """Взаимные SIFT-пары вне рамок. Координаты служат приближёнными ориентирами."""
    sift = cv.SIFT_create(4000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    matcher = cv.BFMatcher()
    back = matcher.match(db, da)
    found = {}
    for m, n in matcher.knnMatch(da, db, k=2):
        if m.distance >= 0.75 * n.distance or back[m.trainIdx].trainIdx != m.queryIdx:
            continue
        x, y = ka[m.queryIdx].pt
        u, v = kb[m.trainIdx].pt
        if ma[int(y), int(x)] and mb[int(v), int(u)]:
            cell = (int(x / 16), int(y / 16))
            found.setdefault(cell, (x, y, u, v))
    pts = np.float32(list(found.values())).reshape(-1, 4)
    if len(pts) >= 16:
        _, mask = cv.findFundamentalMat(pts[:, :2], pts[:, 2:], cv.USAC_MAGSAC, 2.0)
        if mask is not None:
            pts = pts[mask.ravel() > 0]
    return pts


def run():
    cv.setNumThreads(4)
    CACHE.mkdir(parents=True, exist_ok=True)
    model = load_xfeat()
    for key, (im, ma, _), (candidate, mb, _) in pairs():
        a, b = [cv.cvtColor(img, cv.COLOR_BGR2GRAY) for img in (im, candidate)]
        pts = controls(a, b, ma, mb)
        orb = matches(cv.ORB_create(2500), "ORB", a, b)
        xf = matches(model, "XFeat", a, b)
        np.savez(CACHE / key, controls=pts, orb=orb, xf=xf)
        print(key, len(pts), flush=True)


if __name__ == "__main__":
    run()
