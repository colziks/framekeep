"""Локальное сравнение на RC-3D. Внешние зависимости описаны в docs/experiments."""

import csv
import json
import sys
import tarfile
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from ml_app.cv.align import _warp

OUT = Path("artifacts/rc3d")
MODES = ("similarity", "affine", "homography", "magsac")


def pairs():
    with tarfile.open("data/raw/rc3d.tar") as archive:
        for part in range(1, 5):
            root = f"part{part}/"
            meta = json.load(archive.extractfile(root + "coco_annotations.json"))
            # Как в rc3d.py авторов, связываем по позиции. ID 2023 повторяется.
            annotations = meta["annotations"]
            images = meta["images"]
            if len(images) % 3 or len(images) != len(annotations):
                raise ValueError(root)
            for i in range(0, len(images), 3):
                frames = []
                for index in (i, i + 2):
                    item = images[index]
                    name = root + item["file_name"]
                    raw = archive.extractfile(name).read()
                    image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
                    h, w = image.shape[:2]
                    if (w, h) != (item["width"], item["height"]):
                        raise ValueError(name)
                    mask = np.full((h, w), 255, np.uint8)
                    x, y, width, height = annotations[index]["bbox"]
                    cv.rectangle(
                        mask,
                        (int(x), int(y)),
                        (int(x + width), int(y + height)),
                        0,
                        -1,
                    )
                    size = (960, round(960 * h / w))
                    frames.append(
                        (
                            cv.resize(image, size),
                            cv.resize(mask, size, interpolation=cv.INTER_NEAREST),
                            name,
                        )
                    )
                yield f"{part}-{i // 3 + 1:02d}", *frames


def load_xfeat():
    import torch

    root = Path("artifacts/xfeat").resolve()
    sys.path.insert(0, str(root))
    from modules.xfeat import XFeat

    torch.set_num_threads(4)
    weights = torch.load(
        root / "weights/xfeat.pt", map_location="cpu", weights_only=True
    )
    return XFeat(weights=weights, top_k=2500)


def matches(detector, method, a, b):
    if method == "XFeat":
        return detector.match_xfeat(b[:, :, None], a[:, :, None], min_cossim=0.82)
    ka, da = detector.detectAndCompute(a, None)
    kb, db = detector.detectAndCompute(b, None)
    if da is None or db is None or len(da) < 2:
        return [], []
    pairs = cv.BFMatcher(detector.defaultNorm()).knnMatch(db, da, k=2)
    good = sorted(
        [m for m, n in pairs if m.distance < 0.75 * n.distance],
        key=lambda m: m.distance,
    )
    return np.float32([kb[m.queryIdx].pt for m in good]), np.float32(
        [ka[m.trainIdx].pt for m in good]
    )


def fit(mode, src, dst, a, b, stats):
    cv.setRNGSeed(42)
    if mode == "ecc":
        try:
            score, reverse = cv.findTransformECC(
                a,
                b,
                np.eye(2, 3, dtype=np.float32),
                cv.MOTION_EUCLIDEAN,
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 50, 1e-5),
            )
        except cv.error:
            stats["reason"] = "ecc_failure"
            return None
        if score < 0.85:
            stats["reason"] = "ecc_score"
            return None
        return np.vstack([cv.invertAffineTransform(reverse), [0, 0, 1]])
    if len(src) < 12:
        stats["reason"] = "matches"
        return None
    if mode in ("affine", "similarity"):
        estimator = (
            cv.estimateAffine2D if mode == "affine" else cv.estimateAffinePartial2D
        )
        matrix, keep = estimator(src, dst, method=cv.RANSAC, ransacReprojThreshold=3)
        if matrix is not None:
            matrix = np.vstack([matrix, [0, 0, 1]])
    else:
        matrix, keep = cv.findHomography(
            src, dst, cv.RANSAC if mode == "homography" else cv.USAC_MAGSAC, 3
        )
    if matrix is None or not np.isfinite(matrix).all():
        stats["reason"] = "matrix"
        return None
    pts = dst[keep.ravel() > 0]
    stats["inliers"] = len(pts)
    if len(pts) < 12 or len(pts) / len(src) < 0.25:
        stats["reason"] = "inliers"
    elif cv.contourArea(cv.convexHull(pts)) <= 0.06 * a.size:
        stats["reason"] = "spread"
    return matrix


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(4)
    detectors = {
        "ORB": cv.ORB_create(2500),
        "SIFT": cv.SIFT_create(2500),
        "AKAZE": cv.AKAZE_create(),
        "XFeat": load_xfeat(),
        "ECC": None,
    }
    print("OpenCV", cv.__version__, flush=True)
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for key, (im, ma, na), (candidate, mb, nb) in pairs():
            a, b = [cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in (im, candidate)]
            assert a.shape == b.shape
            cv.imwrite(
                str(OUT / f"{key}.jpg"),
                cv.resize(np.hstack([im, candidate]), (960, a.shape[0] // 2)),
            )
            for method, detector in detectors.items():
                start = perf_counter()
                src, dst = (
                    matches(detector, method, a, b)
                    if detector is not None
                    else ([], [])
                )
                base = perf_counter() - start
                for mode in MODES if detector is not None else ("ecc",):
                    start = perf_counter()
                    row = {
                        "pair": key,
                        "reference": na,
                        "candidate": nb,
                        "method": method,
                        "mode": mode,
                        "matches": len(src),
                        "inliers": 0,
                        "reason": "ok",
                        "ms": None,
                        "coverage": None,
                        "before": None,
                        "after": None,
                    }
                    matrix = fit(mode, src, dst, a, b, row)
                    result = None
                    if row["reason"] == "ok":
                        result = _warp(a, b, candidate, matrix, method)
                        if result is None:
                            row["reason"] = "warp_check"
                    row["ms"] = round(1000 * (base + perf_counter() - start), 2)
                    if result is not None:
                        z = cv.cvtColor(result.candidate, cv.COLOR_BGR2GRAY)
                        valid = (
                            result.valid_mask
                            & ma
                            & mb
                            & cv.warpPerspective(mb, matrix, a.shape[::-1])
                        )
                        valid[valid < 255] = 0
                        row["coverage"] = round(result.alignment.coverage, 3)
                        if cv.countNonZero(valid):
                            for field, img in (("before", b), ("after", z)):
                                row[field] = round(
                                    cv.mean(cv.absdiff(a, img), valid)[0], 3
                                )
                    if matrix is not None and (result is not None or mode == "magsac"):
                        warped = cv.warpPerspective(candidate, matrix, a.shape[::-1])
                        overlay = cv.addWeighted(im, 0.5, warped, 0.5, 0)
                        cv.imwrite(
                            str(OUT / f"{key}-{method}-{mode}.jpg"),
                            cv.resize(overlay, (480, a.shape[0] // 2)),
                        )
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            stream.flush()
            print(key, flush=True)


if __name__ == "__main__":
    run()
