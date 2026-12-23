"""Практическая проверка align на RGB без весов и глубины."""

import csv
import json
import tarfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2 as cv
import numpy as np
from ml_app.cv.align import align_classical as align
from skimage.metrics import structural_similarity

OUT = Path("artifacts/rgb")


def pairs():
    with tarfile.open("data/raw/rc3d.tar") as archive:
        for part in range(1, 5):
            root = f"part{part}/"
            meta = json.load(archive.extractfile(root + "coco_annotations.json"))
            images = meta["images"]
            for i in range(0, len(images), 3):
                frames = []
                for item in images[i + 1 : i + 3]:
                    data = archive.extractfile(root + item["file_name"]).read()
                    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
                    frames.append(cv.resize(image, (960, 720)))
                x, y, w, h = meta["annotations"][i + 1]["bbox"]
                region = np.zeros((720, 960), np.uint8)
                cv.rectangle(
                    region,
                    (int(x / 2), int(y / 2)),
                    (int((x + w) / 2), int((y + h) / 2)),
                    255,
                    -1,
                )
                yield f"{part}-{i // 3 + 1:02d}", *frames, region


def difference(a, b, mask, region):
    # Сравним долю пикселей выше порога SSIM до морфологии модуля diff.
    x, y = [cv.cvtColor(img, cv.COLOR_BGR2GRAY) for img in (a, b)]
    _, score = structural_similarity(x, y, win_size=7, data_range=255, full=True)
    valid = cv.erode(mask, np.ones((7, 7), np.uint8)) > 0
    changed = score <= 0.75
    return [
        round(float(changed[valid & area].mean() * 100), 2)
        for area in (region == 0, region > 0)
    ]


def run():
    cv.setNumThreads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "pair",
                "method",
                "base_ms",
                "ms",
                "bg_base",
                "region_base",
                "bg",
                "region",
                "coverage",
            ]
        )
        for key, a, b, region in pairs():
            with patch("ml_app.cv.align._refine", lambda a, b, m, r: r):
                start = perf_counter()
                base = align(a, b, 42)
                base_ms = round((perf_counter() - start) * 1000, 2)
            start = perf_counter()
            result = align(a, b, 42)
            ms = round((perf_counter() - start) * 1000, 2)
            scores = [""] * 4
            if result.candidate is not None and base.candidate is not None:
                mask = result.valid_mask & base.valid_mask
                scores = difference(a, base.candidate, mask, region) + difference(
                    a, result.candidate, mask, region
                )
                preview = np.hstack(
                    [
                        a,
                        b,
                        cv.absdiff(a, base.candidate),
                        cv.absdiff(a, result.candidate),
                    ]
                )
                cv.imwrite(
                    str(OUT / f"compare-{key}.jpg"), cv.resize(preview, (1536, 288))
                )
            writer.writerow(
                [
                    key,
                    result.alignment.method,
                    base_ms,
                    ms,
                    *scores,
                    result.alignment.coverage,
                ]
            )


def report():
    with (OUT / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    page = [
        """<!doctype html><html lang="ru"><meta charset="utf-8">
    <title>Framekeep · Сравнение RGB</title>
    <style>body{background:#141b22;color:#f1f5f9;font:16px system-ui;margin:auto;padding:24px;max-width:1500px}
    a,b{color:#81e6c8}img{width:100%;margin:10px 0 28px}header{position:sticky;top:0;background:#141b22;
    padding:16px 0;display:grid;grid-template-columns:repeat(4,1fr);text-align:center}</style>
    <h1>Сравнение RGB · RC-3D</h1><a href="comparison.csv">Таблица CSV</a>
    <p>Пары отсортированы по снижению доли фона с SSIM ≤ 0,75.
    На превью показана абсолютная разница яркости и цвета. Чёрный фон означает близкие цвета.</p>
    <header><b>Кадр A</b><b>Кадр B</b><b>Разница до уточнения</b><b>После уточнения</b></header>"""
    ]
    valid = [r for r in rows if r["bg"]]
    for r in sorted(valid, key=lambda r: float(r["bg"]) - float(r["bg_base"])):
        page.append(
            f"<b>{r['pair']}</b> · Фон {r['bg_base']}% → {r['bg']}% · "
            f"Внутри рамки {r['region_base']}% → {r['region']}% · {r['ms']} мс"
            f'<img loading="lazy" src="compare-{r["pair"]}.jpg" alt="Сравнение кадров">'
        )
    (OUT / "index.html").write_text("".join(page) + "</html>", encoding="utf-8")


if __name__ == "__main__":
    run()
    report()
