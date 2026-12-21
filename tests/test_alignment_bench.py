import numpy as np
import pytest
from alignment_bench import H, W, cases, error_px, estimate, features, valid_mask


def test_known_shift():
    _, a, b, truth = list(cases(42))[1]
    assert np.array_equal(a[26:, :-48], b[:-26, 48:])
    assert error_px(np.eye(3), truth) == pytest.approx(np.hypot(48, 26))
    assert error_px(truth, truth) == 0
    expected = np.zeros((H, W), np.uint8)
    expected[26:, :-48] = 255
    np.testing.assert_array_equal(valid_mask(truth), expected)


@pytest.mark.parametrize("method", [1, 2, 3])
def test_shift_fit(method):
    _, a, b, truth = list(cases(42))[1]
    matrix, inliers = estimate(method, features(a, b), 42)
    assert inliers.sum() >= 4
    assert error_px(matrix, truth) < 2


def test_no_features():
    _, a, b, truth = list(cases(42))[-1]
    assert truth is None
    data = features(a, b)
    for method in (1, 2, 3):
        assert estimate(method, data, 42) == (None, None)
