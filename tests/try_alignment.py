"""Проверка выбранного варианта на двух файлах или синтетической паре."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from alignment_bench import cases
from ml_app.cv.align import align


def read_frame(path):
    frame = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Не удалось прочитать {path}")
    h, w = frame.shape[:2]
    return cv.resize(frame, (960, round(h * 960 / w)))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["classical", "depth", "both"])
    parser.add_argument("images", type=Path, nargs="*")
    args = parser.parse_args()
    if len(args.images) == 2:
        a, b = map(read_frame, args.images)
    elif not args.images:
        _, a, b, _ = list(cases(42))[5]
    else:
        parser.error("Укажите два изображения A и B или не указывайте ни одного")
    cv.setNumThreads(4)
    for mode in ("classical", "depth") if args.backend == "both" else (args.backend,):
        os.environ["ALIGNMENT_BACKEND"] = mode
        start = perf_counter()
        result = align(a, b, 42)
        print(mode, round(perf_counter() - start, 3), "s", result.alignment)
        if result.candidate is None:
            continue
        out = Path("artifacts/try_alignment")
        out.mkdir(parents=True, exist_ok=True)
        overlay = cv.addWeighted(a, 0.5, result.candidate, 0.5, 0)
        h = max(a.shape[0], b.shape[0])
        top = np.zeros((h, 2 * a.shape[1], 3), dtype=np.uint8)
        top[: a.shape[0], : a.shape[1]] = a
        top[: b.shape[0], a.shape[1] :] = b
        preview = np.vstack([top, np.hstack([result.candidate, overlay])])
        for suffix, img in (("preview", preview), ("mask", result.valid_mask)):
            path = out / f"{mode}-{suffix}.png"
            path.write_bytes(cv.imencode(".png", img)[1].tobytes())
            print(path)


if __name__ == "__main__":
    run()
