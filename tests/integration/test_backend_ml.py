"""Публичный API с PostgreSQL, общей файловой системой и CPU-обработчиком ML."""

from io import BytesIO
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_app.main import app as ml
from PIL import Image

from tests.alignment_bench import scene as synthetic_scene
from tests.fixtures.backend import compare, upload
from tests.fixtures.images import image_bytes


@pytest.fixture
def ml_client(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "classical")
    monkeypatch.setenv("ALIGNMENT_BACKEND", "classical")
    monkeypatch.setenv("WORK_WIDTH", "960")
    with TestClient(ml) as service:
        yield service


def _compare_frames(client, scene, reference, candidate):
    return _run(client, [
        upload(client, scene, cv2.imencode(".png", frame)[1].tobytes()).raise_for_status().json()["id"]
        for frame in (reference, candidate)
    ])


def _run(client, ids):
    response = compare(client, *ids)
    assert response.status_code == 202
    url = f"/api/comparisons/{response.json()['comparison_id']}"
    deadline = monotonic() + 15
    while monotonic() < deadline:
        result = client.get(url).raise_for_status().json()
        if result["status"] not in ("queued", "running"):
            return url, result
        sleep(0.05)
    pytest.fail(f"{url} не завершилось за 15 секунд")


def test_comparison_through_review_and_report(client, scene):
    reference = synthetic_scene(42)
    candidate = reference.copy()
    candidate[380:412, 300:332] = 0
    url, result = _compare_frames(client, scene, reference, candidate)
    assert result["status"] == "done", result["error"]
    assert set(result["artifacts"]) == {"reference", "candidate", "difference"}
    for link in result["artifacts"].values():
        with Image.open(BytesIO(client.get(link).raise_for_status().content)) as png:
            assert png.format == "PNG" and png.size == reference.shape[1::-1]
            png.verify()

    findings = result["findings"]
    assert findings and all(item["review_status"] == "pending" for item in findings)
    review = {"status": "accepted", "comment": "Объект появился"}
    response = client.patch(f"/api/findings/{findings[0]['id']}/review", json=review)
    assert response.status_code == 200
    findings[0].update(review_status="accepted", comment=review["comment"])
    assert client.get(url).json()["findings"] == findings
    report = client.get(f"{url}/report").raise_for_status().json()
    assert report["comparison"]["findings"] == findings
    assert report["summary"] == {"accepted": 1, "pending": len(findings) - 1, "rejected": 0}


@pytest.mark.parametrize("status", ["done", "needs_manual_alignment"])
def test_comparison_without_findings(client, scene, status):
    reference = synthetic_scene(42)
    candidate = reference if status == "done" else np.full_like(reference, 150)
    url, result = _compare_frames(client, scene, reference, candidate)
    assert result["status"] == status, result["error"]
    assert result["findings"] == []
    assert bool(result["artifacts"]) == (status == "done")
    assert client.get(f"{url}/report").json()["summary"] == {"accepted": 0, "pending": 0, "rejected": 0}


@pytest.mark.parametrize("reason", ["frame_not_found", "processing_failed"])
def test_missing_or_corrupt_source(client, scene, tmp_path, reason):
    ids = [upload(client, scene, image_bytes()).json()["id"] for _ in range(2)]
    source = tmp_path / "uploads" / ids[1]
    if reason == "frame_not_found":
        source.unlink()
    else:
        source.write_bytes(b"corrupt")
    url, result = _run(client, ids)
    assert result["status"] == "failed" and result["error"]["code"] == reason
    assert not result["findings"] and result["artifacts"] is None
    assert client.get(f"{url}/report").status_code == 409
