"""Локальный эксперимент с известной геометрией. Запуск из корня проекта."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

W, H = 960, 540
SIZE = W, H
CORNERS = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
METHODS = [
    "A0 · Без коррекции",
    "A1 · Similarity / RANSAC",
    "A2 · Гомография / RANSAC",
    "A3 · Гомография / MAGSAC++",
]


def scene(seed):
    """Рисует интерьер с деталями на разных участках кадра."""
    rng = np.random.default_rng(seed)
    a = np.full((H, W, 3), (192, 212, 219), np.uint8)

    def rect(x, y, w, h, color):
        cv.rectangle(a, (x, y), (x + w, y + h), color, -1)

    ink, wood, paper = (61, 52, 36), (61, 91, 137), (217, 236, 247)
    palette = [
        ink,
        paper,
        (68, 96, 210),
        (114, 132, 47),
        (44, 178, 228),
        (121, 71, 100),
    ]
    rect(0, 433, W, 110, wood)
    rect(35, 40, 320, 320, ink)
    rect(45, 50, 300, 300, (239, 209, 147))
    for x in range(45, 322, 25):
        y = int(rng.integers(135, 255))
        rect(x, y, 24, 350 - y, (141, 122, 91))
        for j in range(y + 6, 342, 13):
            rect(x + 6, j, 5, 6, paper)
    rect(190, 50, 9, 300, ink)
    rect(45, 174, 300, 9, ink)
    for y in (151, 283, 415):
        rect(633, y, 295, 12, wood)
        x = 644
        while x < 896:
            w, h = map(int, rng.integers([12, 57], [32, 113]))
            rect(x, y - h, w, h, palette[rng.integers(len(palette))])
            rect(x + 3, y - h + 10, w - 6, 3, wood)
            rect(x + 4, y - 18, w - 8, 8, paper)
            x += w + 2
    for radius, color in [(69, ink), (62, paper)]:
        cv.circle(a, (492, 115), radius, color, -1)
    for angle in np.arange(12) * np.pi / 6:
        cv.circle(
            a,
            (492 + round(52 * np.cos(angle)), 115 + round(52 * np.sin(angle))),
            3,
            ink,
            -1,
        )
    cv.polylines(a, [np.int32([[460, 92], [492, 115], [530, 87]])], False, ink, 5)
    rect(392, 242, 208, 132, ink)
    rect(400, 250, 192, 116, paper)
    cv.putText(
        a, "TAKE 07", (415, 322), cv.FONT_HERSHEY_DUPLEX, 1.15, ink, 2, cv.LINE_AA
    )
    for _ in range(135):
        x, y = map(int, rng.integers([0, 445], [W, H]))
        rect(x, y, int(rng.integers(8, 65)), 1, (52, 78, 118))
    return a


def cases(seed):
    a = scene(seed)
    turn = np.vstack([cv.getRotationMatrix2D((W / 2, H / 2), 5, 1.04), [0, 0, 1]])
    perspective = cv.getPerspectiveTransform(
        CORNERS, CORNERS + np.float32([[65, 12], [-36, 44], [5, -12], [-20, -32]])
    )
    changed = a.copy()
    cv.circle(changed, (305, 396), 22, (20, 45, 212), -1)
    for name, source, matrix in [
        ("Без сдвига", a, np.eye(3)),
        ("Сдвиг +48, −26", a, np.float64([[1, 0, 48], [0, 1, -26], [0, 0, 1]])),
        ("Поворот 5° и масштаб ×1,04", a, turn),
        ("Перспектива", a, perspective),
        ("Изменение света", cv.convertScaleAbs(a, alpha=0.65, beta=12), turn),
        ("Новый предмет", changed, perspective),
    ]:
        yield name, a, cv.warpPerspective(source, matrix, SIZE), np.linalg.inv(matrix)
    yield "Нет текстуры", a, np.full_like(a, 150), None


def features(a, b):
    orb = cv.ORB_create(nfeatures=2500)
    ka, da = orb.detectAndCompute(cv.cvtColor(a, cv.COLOR_BGR2GRAY), None)
    kb, db = orb.detectAndCompute(cv.cvtColor(b, cv.COLOR_BGR2GRAY), None)
    matches = []
    if da is not None and db is not None and len(da) >= 2:
        pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(db, da, k=2)
        matches = sorted(
            [m for m, n in pairs if m.distance < 0.75 * n.distance],
            key=lambda m: m.distance,
        )
    return ka, kb, matches


def estimate(method, data, seed):
    """Оценивает B → A. Здесь сравниваем модели без порогов приёмки и ECC."""
    ka, kb, matches = data
    if method == 0:
        return np.eye(3), None
    if len(matches) < 4:
        return None, None
    src = np.float32([kb[m.queryIdx].pt for m in matches])
    dst = np.float32([ka[m.trainIdx].pt for m in matches])
    cv.setRNGSeed(seed)
    if method == 1:
        matrix, mask = cv.estimateAffinePartial2D(
            src, dst, method=cv.RANSAC, ransacReprojThreshold=3
        )
        if matrix is not None:
            matrix = np.vstack([matrix, [0, 0, 1]])
    else:
        mode = cv.RANSAC if method == 2 else cv.USAC_MAGSAC
        matrix, mask = cv.findHomography(src, dst, mode, 3)
    if matrix is None or not np.isfinite(matrix).all():
        return None, None
    return matrix, mask.ravel().astype(bool)


def valid_mask(matrix):
    return cv.warpPerspective(
        np.full((H, W), 255, np.uint8), matrix, SIZE, flags=cv.INTER_NEAREST
    )


def error_px(matrix, truth):
    """Средняя ошибка по сетке в общей видимой области, в пикселях A."""
    grid = np.mgrid[10:H:20, 10:W:20][::-1].reshape(2, -1).T.astype(np.float64)
    expected = cv.perspectiveTransform(grid[:, None], truth)[:, 0]
    actual = cv.perspectiveTransform(grid[:, None], matrix)[:, 0]
    visible = ((expected >= 0) & (expected < SIZE)).all(axis=1)
    return float(np.linalg.norm(actual[visible] - expected[visible], axis=1).mean())


def draw_matches(a, b, data, inliers):
    ka, kb, matches = data
    canvas = np.hstack([b, a])
    for m, good in zip(matches[:60], inliers[:60]):
        p = tuple(np.int32(kb[m.queryIdx].pt))
        q = tuple(np.int32(ka[m.trainIdx].pt) + [W, 0])
        color = (116, 255, 89) if good else (84, 74, 255)
        cv.line(canvas, p, q, color, 2, cv.LINE_AA)
        for point in (p, q):
            cv.circle(canvas, point, 5, color, -1)
    return canvas


def run(out, seed):
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def save(name, image):
        (out / (name + ".png")).write_bytes(cv.imencode(".png", image)[1].tobytes())

    for i, (name, a, b, truth) in enumerate(cases(seed)):
        save(f"{i}-a", a)
        save(f"{i}-b", b)
        start = perf_counter()
        data = features(a, b)
        feature_ms = (perf_counter() - start) * 1000
        for suffix, img, points in zip(("ka", "kb"), (a, b), data[:2]):
            save(
                f"{i}-{suffix}",
                cv.drawKeypoints(img, points, None, color=(20, 255, 155)),
            )
        for j, method in enumerate(METHODS):
            key = f"{i}-{j}"
            start = perf_counter()
            matrix, keep = estimate(j, data, seed)
            if matrix is not None:
                aligned = cv.warpPerspective(b, matrix, SIZE)
                mask = valid_mask(matrix)
            elapsed = (perf_counter() - start) * 1000 + (feature_ms if j else 0)
            row = {
                "case": name,
                "method": method,
                "seed": seed,
                "key": key,
                "matches": len(data[2]) if j else None,
                "inliers": int(keep.sum()) if keep is not None else None,
                "error_px": None,
                "coverage": None,
                "ms": round(elapsed, 2),
                "status": "ok" if matrix is not None else "failed",
            }
            rows.append(row)
            if matrix is None:
                continue
            if truth is not None:
                row["error_px"] = round(error_px(matrix, truth), 3)
            row["coverage"] = round(np.count_nonzero(mask) / mask.size * 100, 2)
            save(key + "-aligned", aligned)
            save(key + "-mask", mask)
            delta = cv.absdiff(a, aligned)
            delta[mask == 0] = 0
            save(key + "-delta", cv.convertScaleAbs(delta, alpha=3))
            if keep is not None:
                save(key + "-matches", draw_matches(a, b, data, keep))
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    template = (
        Path(__file__).with_name("alignment_report.html").read_text(encoding="utf-8")
    )
    (out / "index.html").write_text(
        template.replace("__ROWS__", json.dumps(rows)), encoding="utf-8"
    )
    print(out / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("artifacts/alignment"))
    args = parser.parse_args()
    run(args.out, args.seed)
