import cv2 as cv
import numpy as np
from registration_eval import GRID, metrics
from registration_local import refine
from registration_report import passed


def test_guard_keeps_local_change():
    a = np.full((720, 960), 64, np.uint8)
    b = a.copy()
    cv.circle(b, (440, 310), 32, 235, -1)
    coords = refine(GRID, a, b, fine=True, guard=True)
    np.testing.assert_array_equal(cv.remap(b, coords, None, cv.INTER_LINEAR), b)


def test_reference_error_and_missing_controls():
    a = np.zeros((720, 960), np.uint8)
    mask = np.full_like(a, 255)
    xy = np.float32([[100 + i * 40, 100] for i in range(8)])
    points = np.column_stack((xy, xy + [3, 4])).astype(np.float32)
    row = metrics(GRID, points, a, a, mask, mask)
    assert row["error"] == 5 and not passed(row)
    assert not passed(metrics(GRID, points[:7], a, a, mask, mask))
    assert passed(metrics(GRID + np.float32([3, 4]), points, a, a, mask, mask))
    assert not passed({"error": 1, "coverage": 0.3})
