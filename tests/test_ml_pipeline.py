"""Тесты интеграции CV-пайплайна."""

import numpy as np
import pytest
from ml_app.cv import pipeline
from ml_app.cv.types import AlignmentResult
from ml_app.schemas import Alignment, ArtifactKind, RawFinding


def make_image(width=200, height=100):
    """Создает синтетический BGR-кадр."""
    return np.zeros((height, width, 3), dtype=np.uint8)


def successful_alignment(reference, candidate, seed):
    """Тестовая подстановка успешного выравнивания."""
    return AlignmentResult(
        alignment=Alignment(
            method="test",
            status="ok",
            inliers=100,
            inlier_ratio=1.0,
            coverage=1.0,
        ),
        candidate=candidate.copy(),
        valid_mask=np.full(
            reference.shape[:2],
            255,
            dtype=np.uint8,
        ),
    )


def synthetic_difference(reference, candidate, valid_mask):
    """Тестовая карта различий на основе разности пикселей."""
    difference = np.abs(
        reference.astype(np.float32)
        - candidate.astype(np.float32)
    )

    return difference.mean(axis=2) / 255.0


def synthetic_regions(difference, valid_mask):
    """Тестовое выделение области изменений."""
    ys, xs = np.where(
        (difference > 0.1) & (valid_mask > 0)
    )

    if xs.size == 0:
        return []

    x = int(xs.min())
    y = int(ys.min())
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)

    return [
        RawFinding(
            type="visual_change",
            bbox_xywh=(x, y, width, height),
            score=float(difference[ys, xs].mean()),
            source="absdiff",
        )
    ]


@pytest.fixture
def mock_cv(monkeypatch):
    """Подменяет незавершенные алгоритмы команды."""
    monkeypatch.setattr(
        pipeline.align,
        "align",
        successful_alignment,
    )
    monkeypatch.setattr(
        pipeline.diff,
        "compute_difference",
        synthetic_difference,
    )
    monkeypatch.setattr(
        pipeline.diff,
        "extract_regions",
        synthetic_regions,
    )


def test_resize_preserves_aspect_ratio():
    image = make_image(width=200, height=100)

    result = pipeline.resize_frame(image, width=100)

    assert result.shape == (50, 100, 3)
    assert result.dtype == np.uint8


def test_resize_invalid_width():
    with pytest.raises(ValueError):
        pipeline.resize_frame(make_image(), width=0)


def test_resize_empty_image():
    image = np.empty((0, 0, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        pipeline.resize_frame(image, width=100)


def test_identical_frames(mock_cv):
    reference = make_image()
    candidate = reference.copy()

    result = pipeline.compare(
        reference,
        candidate,
        work_width=200,
        mode="classical",
        seed=75,
    )

    assert result.status == "done"
    assert result.findings == []
    assert not result.images[ArtifactKind.difference].any()


def test_synthetic_change(mock_cv):
    reference = make_image()
    candidate = reference.copy()

    candidate[20:40, 30:60] = 255

    result = pipeline.compare(
        reference,
        candidate,
        work_width=200,
        mode="classical",
        seed=75,
    )

    assert result.status == "done"
    assert len(result.findings) == 1

    finding = result.findings[0]

    assert finding.bbox_xywh == (30, 20, 30, 20)
    assert finding.score == pytest.approx(1.0)
    assert finding.type == "visual_change"


def test_manual_alignment(monkeypatch):
    def failed_alignment(reference, candidate, seed):
        return AlignmentResult(
            alignment=Alignment(
                method="test",
                status="needs_manual_alignment",
                inliers=0,
                inlier_ratio=0.0,
                coverage=0.0,
            ),
            candidate=None,
            valid_mask=None,
        )

    monkeypatch.setattr(
        pipeline.align,
        "align",
        failed_alignment,
    )

    result = pipeline.compare(
        make_image(),
        make_image(),
        work_width=200,
        mode="classical",
        seed=75,
    )

    assert result.status == "needs_manual_alignment"
    assert result.findings == []
    assert result.images == {}


def test_coordinate_space(mock_cv):
    result = pipeline.compare(
        make_image(width=400, height=200),
        make_image(width=400, height=200),
        work_width=100,
        mode="classical",
        seed=75,
    )

    assert result.coordinate_space.width == 100
    assert result.coordinate_space.height == 50
    assert result.coordinate_space.scale_to_original == 4.0


def test_working_images(mock_cv):
    result = pipeline.compare(
        make_image(),
        make_image(),
        work_width=100,
        mode="classical",
        seed=75,
    )

    assert set(result.images) == {
        ArtifactKind.reference,
        ArtifactKind.candidate,
        ArtifactKind.difference,
    }

    assert result.images[ArtifactKind.reference].shape == (
        50, 100, 3
    )
    assert result.images[ArtifactKind.candidate].shape == (
        50, 100, 3
    )
    assert result.images[ArtifactKind.difference].shape == (
        50, 100
    )

    for image in result.images.values():
        assert image.dtype == np.uint8


def test_invalid_area_is_excluded(mock_cv, monkeypatch):
    def masked_alignment(reference, candidate, seed):
        mask = np.full(
            reference.shape[:2],
            255,
            dtype=np.uint8,
        )

        mask[:, :50] = 0

        return AlignmentResult(
            alignment=Alignment(
                method="test",
                status="ok",
                inliers=100,
                inlier_ratio=1.0,
                coverage=0.75,
            ),
            candidate=candidate.copy(),
            valid_mask=mask,
        )

    monkeypatch.setattr(
        pipeline.align,
        "align",
        masked_alignment,
    )

    reference = make_image()
    candidate = reference.copy()
    candidate[:, :50] = 255

    result = pipeline.compare(
        reference,
        candidate,
        work_width=200,
        mode="classical",
        seed=75,
    )

    assert result.findings == []
    assert not result.images[ArtifactKind.difference].any()


def test_ranking_integration(mock_cv, monkeypatch):
    findings = [
        RawFinding(
            type="visual_change",
            bbox_xywh=(10, 10, 20, 20),
            score=score,
            source="ssim",
        )
        for score in [0.2, 0.9, 0.5]
    ]

    monkeypatch.setattr(
        pipeline.diff,
        "extract_regions",
        lambda difference, valid_mask: findings,
    )

    result = pipeline.compare(
        make_image(),
        make_image(),
        work_width=200,
        mode="classical",
        seed=75,
    )

    assert [item.score for item in result.findings] == [
        0.9, 0.5, 0.2
    ]


def test_classical_does_not_call_detector(mock_cv, monkeypatch):
    def unexpected_detector(*args, **kwargs):
        pytest.fail("Detector called in classical mode")

    monkeypatch.setattr(
        pipeline.detector,
        "detect_changes",
        unexpected_detector,
    )

    result = pipeline.compare(
        make_image(),
        make_image(),
        work_width=200,
        mode="classical",
        seed=75,
    )

    assert result.status == "done"


def test_detector_mode(mock_cv, monkeypatch):
    finding = RawFinding(
        type="missing",
        bbox_xywh=(10, 10, 20, 20),
        score=0.95,
        source="detector",
    )

    monkeypatch.setattr(
        pipeline.detector,
        "detect_changes",
        lambda reference, candidate: [finding],
    )

    result = pipeline.compare(
        make_image(),
        make_image(),
        work_width=200,
        mode="detector",
        seed=75,
    )

    assert result.status == "done"
    assert result.findings == [finding]


def test_invalid_difference_map(mock_cv, monkeypatch):
    monkeypatch.setattr(
        pipeline.diff,
        "compute_difference",
        lambda reference, candidate, valid_mask: np.full(
            reference.shape[:2],
            np.nan,
            dtype=np.float32,
        ),
    )

    with pytest.raises(ValueError):
        pipeline.compare(
            make_image(),
            make_image(),
            work_width=200,
            mode="classical",
            seed=75,
        )
