import cv2 as cv
import numpy as np
from alignment_bench import cases
from ml_app.cv.align import align_classical as align


def test_shift_and_mask():
    _, a, b, _ = list(cases(42))[1]
    result = align(a, b, 42)
    assert result.alignment.status == "ok"
    assert result.alignment.inliers >= 12
    assert result.candidate.shape == a.shape
    mask = result.valid_mask
    assert mask.dtype == np.uint8 and mask.shape == a.shape[:2]
    assert not mask[:24].any() and not mask[:, -46:].any()
    assert np.all(mask[28:, :-50] == 255)
    assert (
        cv.mean(cv.cvtColor(cv.absdiff(a, result.candidate), cv.COLOR_BGR2GRAY), mask)[
            0
        ]
        < 5
    )


def test_ecc_without_keypoints():
    y, x = np.mgrid[:160, :220]
    a = (230 * np.exp(-((x - 90) ** 2 / 1600 + (y - 60) ** 2 / 500))).astype(np.uint8)
    a = cv.cvtColor(a, cv.COLOR_GRAY2BGR)
    b = cv.warpAffine(a, np.float32([[1, 0, 5], [0, 1, -3]]), (220, 160))
    result = align(a, b, 42)
    assert result.alignment.method == "ecc"
    assert cv.absdiff(a, result.candidate).mean() < 1


def test_no_texture_requires_manual_alignment():
    _, a, b, _ = list(cases(42))[-1]
    result = align(a, b, 42)
    assert result.alignment.status == "needs_manual_alignment"
    assert result.candidate is result.valid_mask is None


def test_local_camera_shift_preserves_new_object():
    rng = np.random.default_rng(42)
    a = cv.GaussianBlur(rng.integers(0, 256, (360, 480), dtype=np.uint8), (5, 5), 1)
    a = cv.cvtColor(a, cv.COLOR_GRAY2BGR)
    y, x = np.indices(a.shape[:2], dtype=np.float32)
    b = cv.remap(a, x + 2 * np.sin(y / 38), y, cv.INTER_LINEAR)
    cv.circle(b, (210, 190), 16, (0, 0, 255), -1)
    result = align(a, b, 42)
    assert result.alignment.method == "orb_magsac_lk"
    assert np.all(result.candidate[190, 210] == [0, 0, 255])
    assert (
        cv.absdiff(a, result.candidate)[10:-10, 10:-10].mean()
        < cv.absdiff(a, b)[10:-10, 10:-10].mean() / 2
    )
    assert result.alignment.coverage == np.mean(result.valid_mask > 0)
