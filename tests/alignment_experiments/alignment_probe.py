"""Проверка полных RGB-пар из начальных фрагментов архивов CYWS-3D."""

import csv
import re
import tarfile
from pathlib import Path

import cv2 as cv
import numpy as np
from ml_app.cv.align import align


def pairs(path, pattern):
    pending = {}
    with tarfile.open(path, "r:") as archive:
        try:
            for member in archive:
                match = re.fullmatch(pattern, member.name)
                if not match or not member.isfile() or member.size > 8 * 1024**2:
                    continue
                key, index = match.groups()
                buf = archive.extractfile(member).read()
                image = cv.imdecode(np.frombuffer(buf, np.uint8), cv.IMREAD_COLOR)
                h, w = image.shape[:2]
                frame = cv.resize(image, (960, round(960 * h / w)))
                if index == "0":
                    pending[key] = frame
                elif key in pending:
                    yield Path(key).name, pending.pop(key), frame
        except tarfile.ReadError as exc:
            if "unexpected end of data" not in str(exc):
                raise


def run():
    out = Path("artifacts/probe")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "dataset",
                "pair",
                "method",
                "inliers",
                "ratio",
                "coverage",
                "mae_before",
                "mae_after",
            ]
        )
        for dataset, pattern in [
            ("rc", r"(part1/\w+)_(0|2)\.jpg"),
            ("kc", r"([0-9_]+)_(0|1)\.png"),
        ]:
            for key, a, b in pairs(f"data/raw/{dataset}-start.tar", pattern):
                result = align(a, b, 42)
                info = result.alignment
                errors = []
                if result.candidate is not None:
                    for image in (b, result.candidate):
                        delta = cv.cvtColor(cv.absdiff(a, image), cv.COLOR_BGR2GRAY)
                        errors.append(round(cv.mean(delta, result.valid_mask)[0], 2))
                    preview = np.hstack([a, b, result.candidate])
                    (out / f"{key}.jpg").write_bytes(
                        cv.imencode(".jpg", preview)[1].tobytes()
                    )
                writer.writerow(
                    [
                        dataset,
                        key,
                        info.method,
                        info.inliers,
                        round(info.inlier_ratio, 3),
                        round(info.coverage, 3),
                        *(errors or ["", ""]),
                    ]
                )


if __name__ == "__main__":
    run()
