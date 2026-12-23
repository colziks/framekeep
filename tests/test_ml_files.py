"""Тесты чтения исходников и публикации PNG."""

from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
from ml_app.files import (
    get_frame_path,
    load_frame,
    publish_artifacts,
)
from ml_app.schemas import ArtifactKind


@pytest.fixture
def source_frame(tmp_path):
    frame_id = uuid4()

    image = np.zeros((80, 100, 3), dtype=np.uint8)
    image[20:40, 30:50] = (0, 0, 255)

    success, encoded = cv2.imencode(".png", image)
    assert success

    path = tmp_path / str(frame_id)
    path.write_bytes(encoded.tobytes())

    return frame_id, image


def test_get_frame_path(tmp_path, source_frame):
    frame_id, _ = source_frame

    assert get_frame_path(tmp_path, frame_id) == (
        tmp_path / str(frame_id)
    )


def test_load_frame(tmp_path, source_frame):
    frame_id, expected = source_frame

    actual = load_frame(tmp_path, frame_id)

    assert actual.shape == (80, 100, 3)
    assert actual.dtype == np.uint8
    assert np.array_equal(actual, expected)


def test_missing_frame(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_frame(tmp_path, uuid4())


def test_empty_frame(tmp_path):
    frame_id = uuid4()
    (tmp_path / str(frame_id)).write_bytes(b"")

    with pytest.raises(ValueError):
        load_frame(tmp_path, frame_id)


def test_invalid_frame(tmp_path):
    frame_id = uuid4()
    (tmp_path / str(frame_id)).write_bytes(b"not an image")

    with pytest.raises(ValueError):
        load_frame(tmp_path, frame_id)


def test_publish_artifacts(tmp_path):
    job_id = uuid4()

    image = np.zeros((80, 100, 3), dtype=np.uint8)
    difference = np.zeros((80, 100), dtype=np.uint8)

    images = {
        ArtifactKind.reference: image,
        ArtifactKind.candidate: image,
        ArtifactKind.difference: difference,
    }

    result = publish_artifacts(tmp_path, job_id, images)

    assert set(result) == set(images)

    directory = tmp_path / str(job_id)

    for kind, expected in images.items():
        path = directory / f"{kind.value}.png"

        assert path.is_file()

        actual = cv2.imread(
            str(path),
            cv2.IMREAD_UNCHANGED,
        )

        assert np.array_equal(actual, expected)

    assert len(list(directory.iterdir())) == 3


def test_interrupted_publication(tmp_path, monkeypatch):
    job_id = uuid4()
    image = np.zeros((80, 100, 3), dtype=np.uint8)

    images = {
        ArtifactKind.reference: image,
        ArtifactKind.candidate: image,
        ArtifactKind.difference: image,
    }

    original_replace = Path.replace

    def broken_replace(self, target):
        if target.name == "candidate.png":
            raise OSError("Simulated publication failure")

        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", broken_replace)

    with pytest.raises(OSError):
        publish_artifacts(tmp_path, job_id, images)

    directory = tmp_path / str(job_id)

    assert list(directory.iterdir()) == []
