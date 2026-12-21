"""Локальная интерполяция соответствий и уточнение оптическим потоком."""

import tarfile
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from ml_app.cv.depth_geometry import correct, fuse, mesh, project_depth


def refine(mapping, a, b, fine=False, guard=False):
    if mapping is None:
        return None
    aligned = cv.remap(b, mapping, None, cv.INTER_LINEAR)
    if guard:
        # При малом расхождении фона дополнительная деформация может стереть предмет.
        valid = cv.inRange(mapping, (0, 0), (b.shape[1] - 1, b.shape[0] - 1))
        if (
            cv.countNonZero(valid) > a.size * 0.55
            and cv.mean(cv.absdiff(a, aligned), valid)[0] < 8
        ):
            return mapping
    if fine:
        dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        dis.setVariationalRefinementIterations(2)
        clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(16, 12))
        flow = dis.calc(clahe.apply(a), clahe.apply(aligned), None)
    else:
        flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST).calc(
            a, aligned, None
        )
    y, x = np.indices(a.shape, dtype=np.float32)
    if guard:
        # Не растягиваем край карты в места, где нет исходной проекции.
        outside = (
            cv.inRange(
                flow + np.dstack([x, y]), (0, 0), (b.shape[1] - 1, b.shape[0] - 1)
            )
            == 0
        )
        flow[outside] = 0
    return cv.remap(
        mapping,
        x + flow[:, :, 0],
        y + flow[:, :, 1],
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )


@lru_cache(maxsize=1)
def depth_index():
    with tarfile.open("data/raw/rc3d.tar") as archive:
        return {f.name: (f.offset_data, f.size) for f in archive if "/depth_" in f.name}


def depth_map(name):
    p = Path(name)
    offset, size = depth_index()[(p.parent / f"depth_{p.stem}.png").as_posix()]
    with open("data/raw/rc3d.tar", "rb") as stream:
        stream.seek(offset)
        depth = cv.imdecode(
            np.frombuffer(stream.read(size), np.uint8), cv.IMREAD_UNCHANGED
        )
    return cv.resize(depth.astype(np.float32) / 1000, (960, 720))


def project(points, name):
    """Глубина A из RC-3D и PnP по соответствиям A → B, с приближённой калибровкой."""
    return project_depth(points, depth_map(name))


def variants(stage, data, im, candidate, na, nb):
    if stage == "local":
        local = mesh(data["xf"])
        return {"mesh": local, "mesh_dis": refine(local, im, candidate)}
    if stage == "depth":
        geom = project(data["xf"], na)
        return {"depth": geom, "depth_dis": refine(geom, im, candidate)}
    if stage == "fine":
        geom = project(data["xf"], na)
        return {
            "depth_fine": refine(geom, im, candidate, True),
            "mesh_fine": refine(mesh(data["xf"]), im, candidate, True),
        }
    if stage == "correct":
        geom = project(data["xf"], na)
        adjusted = correct(geom, data["xf"])
        return {"corrected": refine(adjusted, im, candidate, True)}
    if stage in ("fusion", "guard"):
        geom = project(data["xf"], na)
        options = [geom, correct(geom, data["xf"]), mesh(data["xf"])]
        maps = [refine(m, im, candidate, True, stage == "guard") for m in options]
        return {stage: fuse(maps, im, candidate)}
    raise ValueError(stage)
