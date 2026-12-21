import numpy as np
import pytest
from ml_app import alignment_models
from ml_app.cv import align
from ml_app.cv.depth_align import _result


def test_default_does_not_load_weights(monkeypatch):
    monkeypatch.delenv("ALIGNMENT_BACKEND", raising=False)
    monkeypatch.setattr(
        alignment_models, "load_models", lambda: pytest.fail("unexpected model load")
    )
    image = np.zeros((128, 128, 3), np.uint8)
    assert align.align(image, image, 42).alignment.method == "none"


def test_depth_uses_same_manual_contract(monkeypatch):
    monkeypatch.setenv("ALIGNMENT_BACKEND", "depth")
    monkeypatch.setattr(alignment_models, "load_models", lambda: (None, None))
    a = np.zeros((128, 128, 3), np.uint8)
    result = align.align(a, a, 42)
    assert result.alignment.method == "xfeat_depth"
    assert result.alignment.status == "needs_manual_alignment"
    assert result.candidate is result.valid_mask is None


def test_invalid_backend_is_explicit(monkeypatch):
    monkeypatch.setenv("ALIGNMENT_BACKEND", "unknown")
    a = np.zeros((128, 128, 3), np.uint8)
    with pytest.raises(ValueError, match="ALIGNMENT_BACKEND"):
        align.align(a, a, 42)


def test_missing_models_do_not_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare"):
        alignment_models.verify_models(tmp_path)
    assert not list(tmp_path.iterdir())


def test_depth_output_coordinates_and_mask():
    y, x = np.indices((180, 320), dtype=np.float32)
    grid = np.dstack((x, y))
    points = grid[10::25, 10::25].reshape(-1, 2).copy()
    a = np.random.default_rng(42).integers(0, 256, x.shape, dtype=np.uint8)
    b = np.repeat(a[:, :, None], 3, axis=2)
    result = _result(a, b, grid, (points, points))
    assert result.alignment.status == "ok"
    np.testing.assert_array_equal(result.candidate, b)
    assert result.valid_mask.shape == a.shape
    assert result.valid_mask.dtype == np.uint8
    assert np.all(result.valid_mask == 255)


def test_depth_rejects_misleading_xfeat_matches():
    y, x = np.indices((240, 320), dtype=np.float32)
    grid = np.dstack((x, y))
    points = grid[10::25, 10::25].reshape(-1, 2).copy()
    a = np.random.default_rng(42).integers(0, 256, x.shape, dtype=np.uint8)
    # Предложенная карта согласуется с точками XFeat, хотя кадр сдвинут.
    b = np.repeat(np.roll(a, 16, axis=1)[:, :, None], 3, axis=2)
    result = _result(a, b, grid, (points, points))
    assert result.alignment.status == "needs_manual_alignment"
    assert result.candidate is result.valid_mask is None


def test_depth_rejects_fragmented_support():
    from ml_app.cv.depth_align import _verified

    y, x = np.indices((240, 320), dtype=np.float32)
    grid = np.dstack((x, y))
    a = np.random.default_rng(42).integers(0, 256, x.shape, dtype=np.uint8)
    mask = np.full(a.shape, 255, np.uint8)
    mask[:, ::10] = 0
    assert not _verified(a, a, grid, mask)


def test_default_alignment_returns_working_frame_without_models(monkeypatch):
    from alignment_bench import cases

    monkeypatch.delenv("ALIGNMENT_BACKEND", raising=False)
    monkeypatch.setattr(
        alignment_models, "load_models", lambda: pytest.fail("unexpected model load")
    )
    _, a, b, _ = list(cases(42))[5]
    result = align.align(a, b, 42)
    assert result.alignment.status == "ok"
    assert result.candidate.shape == a.shape
    assert result.valid_mask.shape == a.shape[:2]
    assert result.valid_mask[396, 305] == 255
    assert result.candidate[396, 305, 2] > 170
    assert result.candidate[396, 305, 1] < 75
