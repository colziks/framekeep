"""Контроль с известным движением камеры и добавленным предметом."""

import csv

import cv2 as cv
import numpy as np
from ml_app.cv.align import align_classical as align
from rc3d_bench import OUT, pairs
from registration_eval import GRID
from registration_local import refine


def difference(a, b, mask):
    return cv.mean(cv.cvtColor(cv.absdiff(a, b), cv.COLOR_BGR2GRAY), mask)[0]


def run():
    cv.setNumThreads(4)
    rng = np.random.default_rng(42)
    with (OUT / "controlled.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["pair", "method", "background_mae", "object_retained", "object_visible"]
        )
        for key, (a, _, _), _ in pairs():
            matrix = cv.getRotationMatrix2D(
                (480, 360), rng.uniform(-4, 4), rng.uniform(0.97, 1.03)
            )
            matrix[:, 2] += rng.uniform(-30, 30, 2)
            center = tuple(map(int, rng.integers([180, 180], [780, 540])))
            changed = a.copy()
            cv.circle(changed, center, 32, (18, 38, 245), -1)
            cv.circle(changed, center, 24, (28, 45, 56), 5)
            cv.line(
                changed,
                (center[0] - 15, center[1]),
                (center[0] + 15, center[1]),
                (245, 245, 245),
                6,
            )
            obj = np.zeros(a.shape[:2], np.uint8)
            cv.circle(obj, center, 32, 255, -1)
            bg = np.zeros_like(obj)
            bg[90:-90, 90:-90] = 255
            cv.circle(bg, center, 42, 0, -1)
            b = cv.warpAffine(changed, matrix, (960, 720))
            result = align(a, b, 42)
            truth = cv.transform(GRID, matrix)
            ideal = cv.remap(b, truth, None, cv.INTER_LINEAR)
            baseline = difference(a, ideal, obj)
            corrected = refine(
                truth,
                cv.cvtColor(a, cv.COLOR_BGR2GRAY),
                cv.cvtColor(b, cv.COLOR_BGR2GRAY),
                True,
            )
            guarded = refine(
                truth,
                cv.cvtColor(a, cv.COLOR_BGR2GRAY),
                cv.cvtColor(b, cv.COLOR_BGR2GRAY),
                True,
                True,
            )
            for method, image, valid in [
                (result.alignment.method, result.candidate, result.valid_mask),
                (
                    "guard_on_truth",
                    cv.remap(b, guarded, None, cv.INTER_LINEAR),
                    np.full_like(obj, 255),
                ),
                (
                    "fine_on_truth",
                    cv.remap(b, corrected, None, cv.INTER_LINEAR),
                    np.full_like(obj, 255),
                ),
            ]:
                if image is None:
                    writer.writerow([key, method, "", "", ""])
                    continue
                writer.writerow(
                    [
                        key,
                        method,
                        round(difference(a, image, bg & valid), 3),
                        round(difference(a, image, obj & valid) / baseline, 3),
                        round(cv.countNonZero(obj & valid) / cv.countNonZero(obj), 3),
                    ]
                )
            if key == "1-03":
                preview = np.hstack(
                    [
                        a,
                        result.candidate,
                        cv.remap(b, corrected, None, cv.INTER_LINEAR),
                        cv.remap(b, guarded, None, cv.INTER_LINEAR),
                    ]
                )
                x, y = center
                tiles = [
                    preview[y - 96 : y + 96, k * 960 + x - 96 : k * 960 + x + 96]
                    for k in range(4)
                ]
                cv.imwrite(str(OUT / "control.png"), np.hstack(tiles))


if __name__ == "__main__":
    run()
