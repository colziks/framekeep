"""Проверка карт A → B по внешним ориентирам RC-3D без изменения align()."""

import csv
import sys

import cv2 as cv
import numpy as np
from rc3d_bench import OUT, pairs
from registration_cache import CACHE

GRID = np.dstack(np.meshgrid(np.arange(960), np.arange(720))).astype(np.float32)


def global_map(points):
    b, a = points
    if len(a) < 4:
        return None
    matrix, _ = cv.findHomography(b, a, cv.USAC_MAGSAC, 3)
    if matrix is None or abs(np.linalg.det(matrix)) < 1e-10:
        return None
    return cv.perspectiveTransform(GRID, np.linalg.inv(matrix))


def metrics(mapping, pts, im, candidate, ma, mb):
    row = {"coverage": 0, "error": "", "within3": "", "mae_gain": ""}
    if mapping is None:
        return row
    valid = cv.inRange(mapping, (0, 0), (959, 719))
    row["coverage"] = round(cv.countNonZero(valid) / valid.size, 3)
    if len(pts) >= 8:
        # Ориентиры, вышедшие за границы, тоже участвуют в расчёте ошибки.
        xy = cv.remap(mapping, pts[:, None, :2].copy(), None, cv.INTER_LINEAR)[:, 0]
        errors = np.linalg.norm(xy - pts[:, 2:], axis=1)
        row["error"] = round(float(np.median(errors)), 2)
        row["within3"] = round(float((errors <= 3).mean()), 3)
    mask = valid & ma & mb & cv.remap(mb, mapping, None, cv.INTER_NEAREST)
    before = cv.mean(cv.absdiff(im, candidate), mask)[0]
    after = cv.mean(
        cv.absdiff(im, cv.remap(candidate, mapping, None, cv.INTER_LINEAR)), mask
    )[0]
    if before:
        row["mae_gain"] = round(100 * (1 - after / before), 2)
    return row


def run(stage):
    cv.setNumThreads(4)
    with (OUT / f"{stage}.csv").open("w", newline="") as stream:
        writer = None
        for key, (a, ma, na), (b, mb, nb) in pairs():
            with np.load(CACHE / f"{key}.npz") as data:
                pts = data["controls"]
                im, candidate = [cv.cvtColor(img, cv.COLOR_BGR2GRAY) for img in (a, b)]
                if stage == "global":
                    models = {
                        "raw": GRID,
                        "orb": global_map(data["orb"]),
                        "xfeat": global_map(data["xf"]),
                    }
                else:
                    from registration_local import variants

                    models = variants(stage, data, im, candidate, na, nb)
                for method, mapping in models.items():
                    row = {"pair": key, "method": method, "controls": len(pts)}
                    row.update(metrics(mapping, pts, im, candidate, ma, mb))
                    if stage == "guard" and mapping is not None:
                        z = cv.remap(b, mapping, None, cv.INTER_LINEAR)
                        preview = np.hstack(
                            [a, b, z, cv.addWeighted(a, 0.5, z, 0.5, 0)]
                        )
                        cv.imwrite(
                            str(OUT / f"guard-{key}.jpg"),
                            cv.resize(preview, (1536, 288)),
                        )
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    run(sys.argv[1])
