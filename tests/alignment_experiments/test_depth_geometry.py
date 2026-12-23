import numpy as np
from ml_app.cv.depth_geometry import project_depth
from registration_eval import GRID
from rgb_depth import fold_percent


def test_detect_reversed_and_collapsed_warps():
    assert fold_percent(GRID) == 0
    assert fold_percent(GRID[:, ::-1].copy()) == 100
    assert fold_percent(np.zeros_like(GRID)) == 100
    assert fold_percent(GRID + 1000) == ""


def test_metric_depth_with_static_camera():
    # Синтетический неплоский фон, одинаковые координаты в обоих кадрах.
    z = 1 + np.sin(GRID[:, :, 0] / 60) ** 2
    points = GRID[50::100, 50::100].reshape(-1, 2).copy()
    coords = project_depth((points, points), z)
    np.testing.assert_allclose(coords, GRID, atol=0.01)
