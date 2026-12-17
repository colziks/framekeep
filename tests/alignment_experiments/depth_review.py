"""Проверка depth без DIS на кэше из registration_cache.py и rgb_depth.py 518."""

import csv
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from ml_app.cv import depth_align as depth
from registration_eval import CACHE, metrics, pairs

OUT = Path("artifacts/review")


def run():
    cv.setNumThreads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "split", "old", "new", "error", "coverage"])
        for key, (a, ma, _), (b, mb, _) in pairs():
            x, y = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (a, b)]
            with np.load(CACHE / f"{key}.npz") as data:
                pts = data["controls"]
                points = tuple(data["xf"])
            z = np.load(f"artifacts/depth/518/{key}.npy").astype(np.float32)
            cv.setRNGSeed(42)
            geom = depth.project_depth(points, z, 42) if len(points[0]) >= 12 else None
            mapping = None
            if geom is not None:
                try:
                    local = depth.mesh(points, x.shape)
                except depth.QhullError:
                    local = None
                mapping = depth.fuse((geom, depth.correct(geom, points), local), x, y)
            with patch.object(depth, "_verified", return_value=True):
                old = depth._result(x, b, mapping, points)
            result = depth._result(x, b, mapping, points)
            split = "dev" if int(key.split("-")[1]) % 2 else "check"
            error = metrics(mapping, pts, x, y, ma, mb)["error"]
            writer.writerow(
                [
                    key,
                    split,
                    old.alignment.status,
                    result.alignment.status,
                    error,
                    old.alignment.coverage,
                ]
            )
            stream.flush()
            if old.candidate is not None:
                for tag, im in [
                    ("a", a),
                    ("b", b),
                    ("warp", old.candidate),
                    ("mask", old.valid_mask),
                ]:
                    cv.imwrite(
                        str(OUT / f"{key}-{tag}.png"),
                        im,
                        [cv.IMWRITE_PNG_COMPRESSION, 1],
                    )


if __name__ == "__main__":
    run()
