"""Локальный подбор classical. Запускать из корня проекта в отдельном процессе."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2 as cv
import numpy as np
import optuna
from ml_app.cv import align as c
from rc3d_bench import pairs as wide
from registration_cache import controls
from rgb_check import difference
from rgb_check import pairs as near

OUT = Path("artifacts/tuning")
OUT.mkdir(parents=True, exist_ok=True)
BASE = c._Settings()
SEED = 42


def gray(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY)


def cases(dev):
    for far, source in [(False, near()), (True, wide())]:
        for idx, row in enumerate(source):
            if (idx % 2 == 0) != dev or (dev and idx % 6):
                continue
            if far:
                key, (a, ma, _), (b, mb, _) = row
            else:
                key, a, b, region = row
                ma = mb = 255 - region
            yield far, key, a, b, ma, mb


def optimize(name, choices, objective, baseline, count, extra=()):
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial({k: getattr(baseline, k) for k in choices})
    for trial in extra:
        study.enqueue_trial(trial)
    cache = {}

    def evaluate(t):
        cfg = replace(
            baseline, **{k: t.suggest_categorical(k, v) for k, v in choices.items()}
        )
        if cfg not in cache:
            cache[cfg] = objective(cfg)
        loss, stats = cache[cfg]
        t.set_user_attr("stats", stats)
        return loss

    study.optimize(evaluate, n_trials=count)
    (OUT / f"{name}.json").write_text(
        json.dumps(
            [dict(params=t.params, loss=t.value, **t.user_attrs) for t in study.trials],
            indent=2,
        )
    )
    print(
        name,
        len(cache),
        study.trials[0].user_attrs,
        study.best_params,
        study.best_trial.user_attrs,
        flush=True,
    )
    return replace(baseline, **study.best_params)


def orb_study():
    scenes = []
    for far, key, a, b, ma, mb in cases(True):
        x, y = gray(a), gray(b)
        check = controls(x, y, ma, mb)
        if len(check) < 8:
            continue
        samples = {}
        for n in (1500, 2500, 4000):
            orb = cv.ORB_create(nfeatures=n)
            ka, da = orb.detectAndCompute(x, None)
            kb, db = orb.detectAndCompute(y, None)
            matches = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(db, da, k=2)
            matches = sorted(matches, key=lambda mn: mn[0].distance)
            samples[n] = (
                np.float32([kb[m.queryIdx].pt for m, _ in matches]),
                np.float32([ka[m.trainIdx].pt for m, _ in matches]),
                np.array(
                    [
                        m.distance / max(1, n.distance) if n.distance else 1
                        for m, n in matches
                    ]
                ),
            )
        scenes.append((far, x, y, b, check, samples))

    def score(cfg):
        loss = 0
        ok = bad = manual = 0
        for far, x, y, b, pts, samples in scenes:
            u, v, r = samples[cfg.features]
            u, v = u[r < cfg.match], v[r < cfg.match]
            err = None
            if len(u) >= cfg.min_points:
                cv.setRNGSeed(SEED)
                h, mask = cv.findHomography(u, v, cv.USAC_MAGSAC, cfg.reprojection)
                if h is not None:
                    good = v[mask.ravel() > 0]
                    if (
                        len(good) >= cfg.min_points
                        and len(good) >= 0.25 * len(u)
                        and cv.contourArea(cv.convexHull(good)) > 0.06 * x.size
                        and c._warp(x, y, b, h, "orb_magsac") is not None
                    ):
                        pred = cv.perspectiveTransform(
                            pts[:, None, :2].copy(), np.linalg.inv(h)
                        )[:, 0]
                        err = float(
                            np.median(np.linalg.norm(pred - pts[:, 2:], axis=1))
                        )
            if err is None:
                manual += 1
                loss += 1 if far else 4
            elif err > 3:
                bad += 1
                loss += 5
            else:
                ok += 1
                loss += err / 3
        return loss + 0.15 * cfg.features / 2500, [ok, bad, manual]

    return optimize(
        "orb",
        {
            "features": [1500, 2500, 4000],
            "match": [0.65, 0.7, 0.75, 0.8, 0.85],
            "reprojection": [1.5, 2.0, 3.0, 4.0, 5.0],
            "min_points": [10, 12, 16, 20],
        },
        score,
        BASE,
        48,
    )


def motion(x, base, i):
    # Вставляем предмет уже после гомографии, чтобы изолировать влияние LK.
    width = [24, 48, 96][i % 3]
    left, top = 240 + 73 * (i % 6), 180 + 81 * (i % 4)
    tile = np.full((width, width, 3), (15, 30, 235), np.uint8)
    for j in range(5, width, 8):
        cv.circle(tile, (j, j), 2, (60, 120, 165), -1)
    a = x.copy()
    b = base.candidate.copy()
    a[top : top + width, left : left + width] = gray(tile)
    b[top : top + width, left + 4 : left + 4 + width] = tile
    res = c._refine(a, b, np.eye(3), replace(base, candidate=b))
    crop = res.candidate[top + 2 : top + width - 2, left - 8 : left + width + 12]
    red = cv.inRange(crop, (0, 0, 180), (40, 65, 255))
    xx = np.where(red)[1]
    return float(xx.mean() - 8 - (width - 1) / 2) if len(xx) else 0.0


def lk_study(cfg):
    dataset = []
    for i, (far, k, a, b, ma, mb) in enumerate(cases(True)):
        if far:
            break
        with (
            patch.object(c, "_SETTINGS", cfg),
            patch.object(c, "_refine", side_effect=lambda x, y, m, r: r) as capture,
        ):
            c.align_classical(a, b, SEED)
        if capture.called:
            args = capture.call_args.args
            mask = cv.erode(ma & args[-1].valid_mask, np.ones((9, 9), np.uint8))
            dataset.append((args, mask))

    def score(settings):
        bg = []
        moves = []
        times = []
        with patch.object(c, "_SETTINGS", settings):
            for i, (args, mask) in enumerate(dataset):
                x, _b, _m, base = args
                start = perf_counter()
                res = c._refine(*args)
                times.append((perf_counter() - start) * 1000)
                diff = cv.absdiff(x, gray(res.candidate))
                bg.append(cv.mean(diff, mask & res.valid_mask)[0])
                moves.append(abs(motion(x, base, i) - 4))
        # Стоимость сетки оцениваем через число отслеживаемых окон и площадь окна.
        complexity = (20 / settings.step * settings.window / 21) ** 2
        loss = float(
            np.mean(bg)
            + 0.7 * np.mean(moves)
            + 0.3 * np.sum(np.array(moves) > 2)
            + 0.025 * complexity
        )
        return loss, [
            float(np.mean(bg)),
            float(np.mean(moves)),
            int(np.sum(np.array(moves) > 2)),
            float(np.median(times)),
        ]

    extra = [
        {"step": s, "window": w, "reverse_error": 0.6, "correction": cap}
        for s, w, cap in [(12, 31, 6.0), (12, 31, 3.0), (16, 25, 5.0), (16, 31, 4.0)]
    ]
    return optimize(
        "lk",
        {
            "step": [12, 16, 20, 24],
            "window": [17, 21, 25, 31],
            "reverse_error": [0.4, 0.6, 0.8, 1.0],
            "correction": [3.0, 4.0, 5.0, 6.0],
        },
        score,
        cfg,
        32,
        extra,
    )


def ecc_samples(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:180, :240]

    def field():
        im = np.zeros_like(x, dtype=float)
        for _ in range(4):
            u, v = rng.uniform([30, 30], [210, 150])
            im += np.exp(-((x - u) ** 2 + (y - v) ** 2) / rng.uniform(200, 1400))
        return np.uint8(235 * im / im.max())

    for j in range(36):
        a = field()
        mat = cv.getRotationMatrix2D((120, 90), rng.uniform(-6, 6), 1.0)
        mat[:, 2] += rng.uniform(-20, 20, 2)
        b = cv.warpAffine(a, mat, (240, 180)) if j < 24 else field()
        yield a, b, mat if j < 24 else None


def ecc_results(seed, iterations):
    out = []
    for a, b, target in ecc_samples(seed):
        try:
            score, mat = cv.findTransformECC(
                a,
                b,
                np.eye(2, 3, dtype=np.float32),
                cv.MOTION_EUCLIDEAN,
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, iterations, 1e-5),
            )
        except cv.error:
            continue
        corners = np.float32([[[20, 20], [220, 20], [20, 160], [220, 160]]])
        accurate = (
            target is not None
            and np.median(
                np.linalg.norm(
                    cv.transform(corners, mat) - cv.transform(corners, target), axis=2
                )
            )
            <= 3
        )
        if (
            c._warp(
                a,
                b,
                cv.cvtColor(b, cv.COLOR_GRAY2BGR),
                np.vstack([cv.invertAffineTransform(mat), [0, 0, 1]]),
                "ecc",
            )
            is not None
        ):
            out.append((score, accurate))
    return out


def ecc_study():
    cache = {}

    def score(cfg):
        if cfg.iterations not in cache:
            cache[cfg.iterations] = ecc_results(SEED, cfg.iterations)
        keep = [v for s, v in cache[cfg.iterations] if s >= cfg.correlation]
        good = int(sum(keep))
        bad = len(keep) - good
        return -good + 5 * bad + cfg.iterations * 0.001, [good, bad]

    result = optimize(
        "ecc",
        {"iterations": [15, 30, 50, 80], "correlation": [0.8, 0.85, 0.9, 0.95, 0.98]},
        score,
        BASE,
        32,
    )
    for cfg in [BASE, result]:
        keep = [v for s, v in ecc_results(43, cfg.iterations) if s >= cfg.correlation]
        print("ecc check", cfg.iterations, cfg.correlation, len(keep), int(sum(keep)))
    (OUT / "fallback.json").write_text(
        json.dumps({"iterations": result.iterations, "correlation": result.correlation})
    )


def configurations():
    tuned = c._Settings(**json.loads((OUT / "local.json").read_text()))
    ecc = json.loads((OUT / "fallback.json").read_text())
    return {
        "base": BASE,
        "local": replace(
            BASE,
            step=tuned.step,
            window=tuned.window,
            correction=tuned.correction,
            reverse_error=tuned.reverse_error,
        ),
        "all": replace(tuned, **ecc),
    }


def check():
    variants = configurations()
    with (OUT / "check.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scene",
                "group",
                "variant",
                "method",
                "error",
                "bg",
                "region",
                "move",
                "ms",
            ]
        )
        for i, (far, key, a, b, ma, mb) in enumerate(cases(False)):
            x = gray(a)
            pts = controls(x, gray(b), ma, mb)
            results = {}
            mask = np.full(x.shape, 255, np.uint8)
            remap = cv.remap
            for name, cfg in variants.items():
                source = []

                def track(im, m, *args, b=b, source=source, remap=remap, **kwargs):
                    if im is b:
                        source.append(m)
                    return remap(im, m, *args, **kwargs)

                with (
                    patch.object(c, "_SETTINGS", cfg),
                    patch.object(cv, "remap", track),
                    patch.object(c, "_warp", wraps=c._warp) as warp,
                    patch.object(c, "_refine", wraps=c._refine) as refine,
                ):
                    start = perf_counter()
                    r = c.align_classical(a, b, SEED)
                    ms = (perf_counter() - start) * 1000
                error = move = ""
                if r.candidate is not None:
                    mask &= r.valid_mask
                    if len(pts) >= 8:
                        if r.alignment.method == "orb_magsac_lk":
                            pred = cv.remap(
                                source[-1],
                                pts[:, None, :2].copy(),
                                None,
                                cv.INTER_LINEAR,
                            )[:, 0]
                        else:
                            pred = cv.perspectiveTransform(
                                pts[:, None, :2].copy(),
                                np.linalg.inv(warp.call_args.args[3]),
                            )[:, 0]
                        error = float(
                            np.median(np.linalg.norm(pred - pts[:, 2:], axis=1))
                        )
                    if not far and refine.called:
                        with patch.object(c, "_SETTINGS", cfg):
                            move = motion(x, refine.call_args.args[-1], i)
                results[name] = (r, error, move, ms)
            for name, (r, error, move, ms) in results.items():
                bg, reg = (
                    ("", "")
                    if far or r.candidate is None
                    else difference(a, r.candidate, mask, 255 - ma)
                )
                writer.writerow(
                    [
                        key,
                        "wide" if far else "near",
                        name,
                        r.alignment.method,
                        error,
                        bg,
                        reg,
                        move,
                        ms,
                    ]
                )
            f.flush()


def motion_check():
    """Сдвиг предмета до запуска всей регистрации при известном искажении фона."""
    variants = configurations()
    y, x = np.indices((720, 960), dtype=np.float32)
    with (OUT / "movement.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "variant", "width", "method", "movement"])
        for i, (far, key, a, _, _, _) in enumerate(cases(False)):
            if far:
                break
            width = [24, 48, 96][i % 3]
            cx, cy = 240 + 73 * (i % 6), 180 + 81 * (i % 4)
            tile = np.full((width, width, 3), (15, 30, 235), np.uint8)
            for j in range(5, width, 8):
                cv.circle(tile, (j, j), 2, (60, 120, 165), -1)
            b = a.copy()
            a[cy : cy + width, cx : cx + width] = tile
            b[cy : cy + width, cx + 4 : cx + width + 4] = tile
            # Плавный сдвиг фона по горизонтали. В центре предмета он нулевой.
            b = cv.remap(
                b, x + 3 * np.sin((y - cy - (width - 1) / 2) / 60), y, cv.INTER_LINEAR
            )
            for name, cfg in variants.items():
                with patch.object(c, "_SETTINGS", cfg):
                    res = c.align_classical(a, b, SEED)
                movement = ""
                if res.candidate is not None:
                    crop = res.candidate[
                        cy + 2 : cy + width - 2, cx - 10 : cx + width + 14
                    ]
                    red = cv.inRange(crop, (0, 0, 180), (40, 65, 255))
                    xx = np.where(red)[1]
                    if len(xx):
                        movement = float(xx.mean() - 10 - (width - 1) / 2)
                w.writerow([key, name, width, res.alignment.method, movement])
            f.flush()


def run(stage):
    cv.setNumThreads(4)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if stage in ("orb", "all"):
        (OUT / "global.json").write_text(json.dumps(asdict(orb_study())))
    if stage in ("lk", "all"):
        cfg = c._Settings(**json.loads((OUT / "global.json").read_text()))
        (OUT / "local.json").write_text(json.dumps(asdict(lk_study(cfg))))
    if stage in ("ecc", "all"):
        ecc_study()
    if stage in ("check", "all"):
        check()
    if stage in ("motion", "all"):
        motion_check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["all", "orb", "lk", "ecc", "check", "motion"],
        default="all",
        nargs="?",
    )
    run(parser.parse_args().stage)
