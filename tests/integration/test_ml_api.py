"""Интеграционные тесты HTTP API и фонового обработчика ML."""

from pathlib import Path
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from ml_app import jobs
from ml_app.cv.types import PipelineResult
from ml_app.main import app
from ml_app.schemas import (
    Alignment,
    ArtifactKind,
    CoordinateSpace,
)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    artifacts = tmp_path / "artifacts"

    uploads.mkdir()
    artifacts.mkdir()

    monkeypatch.setenv("UPLOADS_DIR", str(uploads))
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("MODEL_MODE", "classical")
    monkeypatch.setenv("WORK_WIDTH", "100")
    monkeypatch.setenv("SEED", "75")

    reference_id = uuid4()
    candidate_id = uuid4()

    reference = np.zeros((50, 100, 3), dtype=np.uint8)
    candidate = reference.copy()

    candidate[10:20, 20:40] = 255

    for frame_id, image in (
        (reference_id, reference),
        (candidate_id, candidate),
    ):
        success, encoded = cv2.imencode(".png", image)
        assert success

        (uploads / str(frame_id)).write_bytes(
            encoded.tobytes()
        )

    payload = {
        "job_id": str(uuid4()),
        "reference_frame_id": str(reference_id),
        "candidate_frame_id": str(candidate_id),
    }

    return {
        "uploads": uploads,
        "artifacts": artifacts,
        "payload": payload,
    }


def successful_compare(
    reference,
    candidate,
    work_width,
    mode,
    seed,
):
    assert work_width == 100
    assert mode == "classical"
    assert seed == 75

    difference = cv2.absdiff(reference, candidate)
    difference = cv2.cvtColor(
        difference,
        cv2.COLOR_BGR2GRAY,
    )

    return PipelineResult(
        status="done",
        algo_version="test-v1",
        alignment=Alignment(
            method="test",
            status="ok",
            inliers=100,
            inlier_ratio=1.0,
            coverage=1.0,
        ),
        coordinate_space=CoordinateSpace(
            width=100,
            height=50,
            scale_to_original=1.0,
        ),
        findings=[],
        images={
            ArtifactKind.reference: reference,
            ArtifactKind.candidate: candidate,
            ArtifactKind.difference: difference,
        },
    )


@pytest.fixture
def client(environment, monkeypatch):
    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        successful_compare,
    )

    with TestClient(app) as test_client:
        yield test_client


def wait_for_terminal_status(
    client,
    job_id,
    timeout=5.0,
):
    deadline = monotonic() + timeout

    while monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")

        assert response.status_code == 200

        status = response.json()

        if status["status"] in {
            "done",
            "failed",
            "needs_manual_alignment",
        }:
            return status

        sleep(0.01)

    pytest.fail(
        f"Job {job_id} did not finish within {timeout}s"
    )


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_mode": "classical",
    }


def test_submit_job(client, environment):
    payload = environment["payload"]

    response = client.post("/api/jobs", json=payload)

    assert response.status_code == 202
    assert response.json()["job_id"] == payload["job_id"]
    assert response.json()["status"] == "queued"
    assert response.json()["error"] is None


def test_full_job_lifecycle(client, environment):
    payload = environment["payload"]
    job_id = payload["job_id"]

    response = client.post("/api/jobs", json=payload)

    assert response.status_code == 202

    status = wait_for_terminal_status(client, job_id)

    assert status["status"] == "done"
    assert status["error"] is None

    response = client.get(
        f"/api/jobs/{job_id}/result"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["job_id"] == job_id
    assert result["status"] == "done"
    assert result["alignment"]["status"] == "ok"

    assert result["coordinate_space"] == {
        "width": 100,
        "height": 50,
        "scale_to_original": 1.0,
    }

    assert set(result["artifacts"]) == {
        "reference",
        "candidate",
        "difference",
    }

    target = environment["artifacts"] / job_id

    for kind in ArtifactKind:
        path = target / f"{kind.value}.png"

        assert path.is_file()
        assert cv2.imread(str(path)) is not None

    difference = cv2.imread(
        str(target / "difference.png"),
        cv2.IMREAD_GRAYSCALE,
    )

    assert difference.shape == (50, 100)
    assert np.count_nonzero(difference) == 200

    assert not list(target.glob("*.tmp"))


def test_duplicate_job(client, environment, monkeypatch):
    payload = environment["payload"]
    job_id = payload["job_id"]

    calls = []

    def compare(**kwargs):
        calls.append(1)
        return successful_compare(**kwargs)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        compare,
    )

    first = client.post("/api/jobs", json=payload)
    second = client.post("/api/jobs", json=payload)

    assert first.status_code == 202
    assert second.status_code == 202

    status = wait_for_terminal_status(client, job_id)

    assert status["status"] == "done"

    third = client.post("/api/jobs", json=payload)

    assert third.status_code == 202
    assert third.json()["status"] == "done"

    assert len(calls) == 1
    assert len(app.state.job_store.records) == 1


def test_conflicting_job(client, environment):
    payload = environment["payload"]

    first = client.post("/api/jobs", json=payload)
    assert first.status_code == 202

    conflicting = {
        **payload,
        "reference_frame_id": payload["candidate_frame_id"],
        "candidate_frame_id": payload["reference_frame_id"],
    }

    response = client.post(
        "/api/jobs",
        json=conflicting,
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "job_conflict"


def test_unknown_job_status(client):
    response = client.get(f"/api/jobs/{uuid4()}")

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "job_not_found"


def test_unknown_job_result(client):
    response = client.get(
        f"/api/jobs/{uuid4()}/result"
    )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "job_not_found"


def test_invalid_uuid(client, environment):
    payload = {
        **environment["payload"],
        "job_id": "invalid",
    }

    response = client.post("/api/jobs", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "validation_error"


def test_invalid_path_uuid(client):
    for path in (
        "/api/jobs/invalid",
        "/api/jobs/invalid/result",
    ):
        response = client.get(path)

        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "validation_error"


def test_same_frame_ids(client, environment):
    payload = environment["payload"].copy()

    payload["candidate_frame_id"] = payload[
        "reference_frame_id"
    ]

    response = client.post("/api/jobs", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "same_frames"


def test_missing_frame(client, environment):
    payload = environment["payload"]

    path = (
        environment["uploads"]
        / payload["reference_frame_id"]
    )

    path.unlink()

    response = client.post("/api/jobs", json=payload)

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "frame_not_found"
    assert not app.state.job_store.records


def test_running_and_queued_results(
    client,
    environment,
    monkeypatch,
):
    entered = Event()
    release = Event()

    def compare(**kwargs):
        entered.set()

        if not release.wait(timeout=10):
            raise TimeoutError("Test worker timeout")

        return successful_compare(**kwargs)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        compare,
    )

    first = environment["payload"]

    second = {
        **first,
        "job_id": str(uuid4()),
    }

    try:
        response = client.post("/api/jobs", json=first)
        assert response.status_code == 202
        assert entered.wait(timeout=5)

        response = client.post("/api/jobs", json=second)
        assert response.status_code == 202

        for payload, expected in (
            (first, "running"),
            (second, "queued"),
        ):
            job_id = payload["job_id"]

            response = client.get(f"/api/jobs/{job_id}")

            assert response.status_code == 200
            assert response.json()["status"] == expected

            response = client.get(
                f"/api/jobs/{job_id}/result"
            )

            assert response.status_code == 409
            assert (
                response.json()["detail"]["code"]
                == "result_not_ready"
            )

    finally:
        release.set()

    for payload in (first, second):
        status = wait_for_terminal_status(
            client,
            payload["job_id"],
        )

        assert status["status"] == "done"


def test_manual_alignment(
    client,
    environment,
    monkeypatch,
):
    def compare(**kwargs):
        return PipelineResult(
            status="needs_manual_alignment",
            algo_version="test-v1",
            alignment=Alignment(
                method="test",
                status="needs_manual_alignment",
                inliers=0,
                inlier_ratio=0.0,
                coverage=0.0,
            ),
            coordinate_space=CoordinateSpace(
                width=100,
                height=50,
                scale_to_original=1.0,
            ),
            findings=[],
            images={},
        )

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        compare,
    )

    payload = environment["payload"]
    job_id = payload["job_id"]

    response = client.post("/api/jobs", json=payload)
    assert response.status_code == 202

    status = wait_for_terminal_status(client, job_id)

    assert status["status"] == "needs_manual_alignment"
    assert status["error"] is None

    response = client.get(
        f"/api/jobs/{job_id}/result"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "needs_manual_alignment"
    assert result["artifacts"] == []
    assert result["findings"] == []

    assert not list(environment["artifacts"].iterdir())


def test_failed_processing(
    client,
    environment,
    monkeypatch,
):
    def compare(**kwargs):
        raise RuntimeError("Simulated CV failure")

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        compare,
    )

    payload = environment["payload"]
    job_id = payload["job_id"]

    response = client.post("/api/jobs", json=payload)
    assert response.status_code == 202

    status = wait_for_terminal_status(client, job_id)

    assert status["status"] == "failed"
    assert status["error"]["code"] == "processing_failed"

    response = client.get(
        f"/api/jobs/{job_id}/result"
    )

    assert response.status_code == 409
    assert not list(environment["artifacts"].iterdir())


def test_interrupted_png_publication(
    client,
    environment,
    monkeypatch,
):
    original_replace = Path.replace

    def replace(self, target):
        if Path(target).name == "candidate.png":
            raise OSError("Simulated publication failure")

        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)

    payload = environment["payload"]
    job_id = payload["job_id"]

    response = client.post("/api/jobs", json=payload)
    assert response.status_code == 202

    status = wait_for_terminal_status(client, job_id)

    assert status["status"] == "failed"
    assert status["error"] is not None

    response = client.get(
        f"/api/jobs/{job_id}/result"
    )

    assert response.status_code == 409

    target = environment["artifacts"] / job_id

    assert target.is_dir()
    assert not list(target.iterdir())
