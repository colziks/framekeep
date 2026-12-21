"""Опциональное выравнивание RGB. Модели передаются уже загруженными."""

import cv2 as cv
import numpy as np
from scipy.spatial import QhullError

from ..schemas import Alignment
from .depth_geometry import correct, fuse, mesh, project_depth
from .types import AlignmentResult, Image


def _manual(count=0, ratio=0.0):
    info = Alignment(
        method="xfeat_depth", status="needs_manual_alignment", inliers=count, inlier_ratio=ratio, coverage=0
    )
    return AlignmentResult(info, None, None)


def _verified(a: np.ndarray, b: np.ndarray, mapping: np.ndarray, mask: np.ndarray) -> bool:
    """Проверяет карту A → B по точкам ORB, не участвовавшим в её построении."""
    # Окно SSIM не должно задевать разрывы или границы проекции.
    interior = cv.erode(mask, np.ones((7, 7), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    if cv.countNonZero(interior) < 0.55 * mask.size:
        return False
    detector = cv.ORB_create(nfeatures=4000)
    ka, da = detector.detectAndCompute(a, None)
    kb, db = detector.detectAndCompute(b, None)
    if da is None or db is None or min(len(da), len(db)) < 12:
        return False
    matcher = cv.BFMatcher(cv.NORM_HAMMING)
    back = matcher.match(db, da)
    pairs = [
        m
        for m, n in matcher.knnMatch(da, db, k=2)
        if m.distance < 0.8 * n.distance and back[m.trainIdx].trainIdx == m.queryIdx
    ]
    if len(pairs) < 12:
        return False
    src = np.float32([ka[m.queryIdx].pt for m in pairs])
    dst = np.float32([kb[m.trainIdx].pt for m in pairs])
    _, keep = cv.findFundamentalMat(src, dst, cv.USAC_MAGSAC, 2.0)
    if keep is None or keep.sum() < 12:
        return False
    src, dst = src[keep.ravel() > 0], dst[keep.ravel() > 0]
    predicted = cv.remap(mapping, src[:, None].copy(), None, cv.INTER_LINEAR)[:, 0]
    error = np.linalg.norm(predicted - dst, axis=1)
    if np.median(error) > 3 or np.mean(error <= 6) < 0.60:
        return False
    # Совпадений на одном небольшом предмете недостаточно для проверки фона.
    return cv.contourArea(cv.convexHull(src[error <= 4])) >= 0.06 * a.size


def _result(a, candidate, mapping, points):
    """Маска исключает выходы за кадр и локальные развороты отображения."""
    h, w = candidate.shape[:2]
    if mapping is None or not np.isfinite(mapping).all():
        return _manual()
    b_pts, a_pts = points
    predicted = cv.remap(mapping, a_pts[:, None].copy(), None, cv.INTER_LINEAR)[:, 0]
    good = a_pts[np.linalg.norm(predicted - b_pts, axis=1) <= 3]
    count = len(good)
    ratio = count / len(a_pts)
    if count < 12 or ratio < 0.25 or cv.contourArea(cv.convexHull(good)) < 0.06 * a.size:
        return _manual(count, ratio)
    mask = cv.inRange(mapping, (0, 0), (w - 1, h - 1))
    origin = mapping[:-1, :-1]
    dx = mapping[:-1, 1:] - origin
    dy = mapping[1:, :-1] - origin
    det = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
    mask[:-1, :-1][det <= 0] = 0
    coverage = cv.countNonZero(mask) / mask.size
    if coverage < 0.55:
        return _manual(count, ratio)
    aligned = cv.remap(candidate, mapping, None, cv.INTER_LINEAR)
    gray = cv.cvtColor(aligned, cv.COLOR_BGR2GRAY)
    b = cv.cvtColor(candidate, cv.COLOR_BGR2GRAY)
    if cv.mean(cv.absdiff(a, gray), mask)[0] > cv.mean(cv.absdiff(a, b), mask)[0] + 1:
        return _manual(count, ratio)
    if not _verified(a, b, mapping, mask):
        return _manual(count, ratio)
    info = Alignment(method="xfeat_depth", status="ok", inliers=count, inlier_ratio=ratio, coverage=coverage)
    return AlignmentResult(info, aligned, mask)


def align_depth(reference: Image, candidate: Image, seed: int, net, xf) -> AlignmentResult:
    """Возвращает B и маску в координатах A либо запрос ручного выравнивания."""
    if reference.shape != candidate.shape or min(reference.shape[:2]) < 64:
        return _manual()
    a, b = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (reference, candidate)]
    if min(a.std(), b.std()) < 3:
        return _manual()
    # У XFeat match_xfeat не обрабатывает пустой набор дескрипторов.
    left, right = [xf.detectAndCompute(xf.parse_input(im[:, :, None]))[0] for im in (b, a)]
    if min(len(left["keypoints"]), len(right["keypoints"])) < 12:
        return _manual()
    i, j = xf.match(left["descriptors"], right["descriptors"], min_cossim=0.82)
    if len(i) < 12:
        return _manual()
    points = left["keypoints"][i].cpu().numpy(), right["keypoints"][j].cpu().numpy()
    depth = net.infer_image(reference, 518)
    if depth.shape != a.shape or not np.isfinite(depth).all() or depth.min() <= 0:
        return _manual()
    cv.setRNGSeed(seed)
    geom = project_depth(points, depth, seed)
    if geom is None:
        return _manual()
    try:
        local = mesh(points, a.shape)
    except QhullError:
        local = None
    options = (geom, correct(geom, points), local)
    mapping = fuse(options, a, b)
    return _result(a, candidate, mapping, points)
