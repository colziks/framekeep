import numpy as np

from tests.metrics import ssim_sweep as experiment


def test_default_regions_match_e2():
    difference = np.zeros((80, 100), np.float32)
    difference[5:10, 5:15] = .25
    difference[20:27, 5:12] = .9
    difference[40:70, 30:80] = .65
    difference[50:54, 45:48] = 0
    mask = np.full(difference.shape, 255, np.uint8)
    mask[:, 70:] = 0
    components = experiment.regions(difference, mask, .25)
    expected = experiment.diff.extract_regions(difference, mask)
    assert [f for area, f in components if area >= 50] == expected
    assert len(expected) == 2
    assert [area for area, _ in components] == [50, 49, 1200]


def test_threshold_includes_boundary():
    difference = np.full((10, 10), .25, np.float32)
    mask = np.ones_like(difference, dtype=np.uint8)
    assert len(experiment.regions(difference, mask, .25)) == 1
    assert not experiment.regions(difference, mask, .26)
