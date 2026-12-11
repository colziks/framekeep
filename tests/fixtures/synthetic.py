"""Синтетические кадры для тестов harness: фон + белые прямоугольники. Цифры на них в отчёт не идут."""
from pathlib import Path

import cv2
import numpy as np


def write_png(path: Path, rects: list[tuple[int, int, int, int]], size: tuple[int, int] = (960, 540)) -> str:
    im = np.full((size[1], size[0], 3), 100, np.uint8)
    for x, y, w, h in rects:
        cv2.rectangle(im, (x, y), (x + w, y + h), (250, 250, 250), -1)
    cv2.imwrite(str(path), im)
    return str(path)
