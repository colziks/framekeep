"""Локальный тест RGB → глубина → совмещение. Никаких весов в рабочем ML."""

import csv
import sys
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from ml_app.cv.depth_geometry import correct, fuse, mesh, project_depth
from rc3d_bench import load_xfeat, matches, pairs
from registration_cache import CACHE
from registration_eval import metrics
from registration_local import refine

ROOT = Path("artifacts/depth")


def load_model():
    import torch

    sys.path.insert(0, str((ROOT / "metric_depth").resolve()))
    from depth_anything_v2.dpt import DepthAnythingV2

    torch.set_num_threads(4)
    model = DepthAnythingV2(
        encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=20
    )
    model.load_state_dict(
        torch.load(ROOT / "model.pth", map_location="cpu", weights_only=True)
    )
    return model.eval()


def elapsed(start):
    return round((perf_counter() - start) * 1000, 2)


def fold_percent(mapping):
    """Доля развёрнутых или схлопнутых ячеек среди видимых треугольников."""
    if mapping is None:
        return ""
    ok = cv.inRange(mapping, (0, 0), (959, 719)) > 0
    valid = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1]
    if not valid.any():
        return ""
    origin = mapping[:-1, :-1]
    dx = mapping[:-1, 1:] - origin
    dy = mapping[1:, :-1] - origin
    det = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
    return round(float((det[valid] <= 0).mean() * 100), 3)


def run(size):
    cv.setNumThreads(4)
    net, xf = load_model(), load_xfeat()
    folder = ROOT / str(size)
    folder.mkdir(exist_ok=True)
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = None
        for key, (a, ma, _), (b, mb, _) in pairs():
            with np.load(CACHE / f"{key}.npz") as data:
                controls = data["controls"]
                points = data["xf"]
            start = perf_counter()
            x, y = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (a, b)]
            current = matches(xf, "XFeat", x, y)
            match_ms = elapsed(start)
            if not np.allclose(points, np.asarray(current), atol=0.01):
                raise ValueError(f"{key}: изменились соответствия")
            t = perf_counter()
            z = net.infer_image(a, size)
            depth_ms = elapsed(t)
            if z.shape != x.shape or not np.isfinite(z).all() or z.min() <= 0:
                raise ValueError(f"{key}: некорректная глубина")
            geom = project_depth(current, z)
            geom_ms = elapsed(start)
            plain = refine(geom, x, y, True, True)
            plain_ms = elapsed(start)
            adjusted = refine(correct(geom, current), x, y, True, True)
            mesh_start = perf_counter()
            local = refine(mesh(current), x, y, True, True)
            mesh_ms = match_ms + elapsed(mesh_start)
            combined = fuse([plain, adjusted, local], x, y)
            total_ms = elapsed(start)
            results = [("single", plain, plain_ms), ("combined", combined, total_ms)]
            if size == 518:
                results.append(("projection", geom, geom_ms))
                results.append(("mesh", local, round(mesh_ms, 2)))
            for name, mapping, ms in results:
                row = {
                    "pair": key,
                    "method": name,
                    "controls": len(controls),
                    "match_ms": match_ms,
                    "depth_ms": depth_ms if name != "mesh" else 0,
                    "ms": ms,
                    "pnp": int(geom is not None),
                }
                row.update(metrics(mapping, controls, x, y, ma, mb))
                if size == 518:
                    row["fold_pct"] = fold_percent(mapping)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()
            np.save(folder / f"{key}.npy", z.astype(np.float16))
            if combined is not None:
                warped = cv.remap(b, combined, None, cv.INTER_LINEAR)
                low, high = np.percentile(z, [2, 98])
                depth = cv.applyColorMap(
                    np.uint8(255 * np.clip((high - z) / max(high - low, 1e-6), 0, 1)),
                    cv.COLORMAP_INFERNO,
                )
                preview = np.hstack(
                    [a, b, depth, warped, cv.addWeighted(warped, 0.5, a, 0.5, 0)]
                )
                cv.imwrite(
                    str(folder / f"{key}.jpg"),
                    cv.resize(preview, (1600, 240), interpolation=cv.INTER_AREA),
                )
            print(key, depth_ms, total_ms, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
