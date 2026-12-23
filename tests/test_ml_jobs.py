"""Тесты очереди и обработки заданий ML."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import cv2
import numpy as np
import pytest
from ml_app import jobs
from ml_app.config import Settings
from ml_app.cv.types import PipelineResult
from ml_app.schemas import (
    Alignment,
    ArtifactKind,
    CoordinateSpace,
    JobIn,
    JobState,
)


@pytest.fixture
def settings(tmp_path):
    uploads = tmp_path / "uploads"
    artifacts = tmp_path / "artifacts"

    uploads.mkdir()
    artifacts.mkdir()

    return Settings(
        model_mode="classical",
        work_width=100,
        seed=75,
        uploads_dir=uploads,
        artifacts_dir=artifacts,
    )


@pytest.fixture
def store():
    return jobs.JobStore()


@pytest.fixture
def payload(settings):
    reference_id = uuid4()
    candidate_id = uuid4()

    image = np.zeros((50, 100, 3), dtype=np.uint8)

    success, encoded = cv2.imencode(".png", image)
    assert success

    for frame_id in (reference_id, candidate_id):
        path = settings.uploads_dir / str(frame_id)
        path.write_bytes(encoded.tobytes())

    return JobIn(
        job_id=uuid4(),
        reference_frame_id=reference_id,
        candidate_frame_id=candidate_id,
    )


def successful_compare(
    reference,
    candidate,
    work_width,
    mode,
    seed,
):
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
            ArtifactKind.difference: np.zeros(
                (50, 100),
                dtype=np.uint8,
            ),
        },
    )


def test_submit_job(store, settings, payload):
    status = jobs.submit_job(store, settings, payload)

    assert status.job_id == payload.job_id
    assert status.status == JobState.queued
    assert status.error is None

    assert len(store.records) == 1
    assert store.pending.qsize() == 1
    assert store.pending.get_nowait() == payload.job_id


def test_duplicate_submission(store, settings, payload):
    first = jobs.submit_job(store, settings, payload)
    second = jobs.submit_job(store, settings, payload)

    assert first == second
    assert len(store.records) == 1
    assert store.pending.qsize() == 1


def test_concurrent_duplicate_submission(
    store, settings, payload
):
    def submit(_):
        return jobs.submit_job(store, settings, payload)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(submit, range(20)))

    assert all(
        item.status == JobState.queued
        for item in results
    )
    assert len(store.records) == 1
    assert store.pending.qsize() == 1


def test_conflicting_submission(store, settings, payload):
    jobs.submit_job(store, settings, payload)

    conflicting = JobIn(
        job_id=payload.job_id,
        reference_frame_id=payload.candidate_frame_id,
        candidate_frame_id=payload.reference_frame_id,
    )

    with pytest.raises(jobs.JobError) as error:
        jobs.submit_job(store, settings, conflicting)

    assert error.value.status_code == 409
    assert error.value.code == "job_conflict"
    assert store.pending.qsize() == 1


def test_same_frames(store, settings, payload):
    invalid = JobIn(
        job_id=uuid4(),
        reference_frame_id=payload.reference_frame_id,
        candidate_frame_id=payload.reference_frame_id,
    )

    with pytest.raises(jobs.JobError) as error:
        jobs.submit_job(store, settings, invalid)

    assert error.value.status_code == 422
    assert not store.records
    assert store.pending.empty()


def test_missing_source(store, settings, payload):
    path = settings.uploads_dir / str(
        payload.reference_frame_id
    )
    path.unlink()

    with pytest.raises(jobs.JobError) as error:
        jobs.submit_job(store, settings, payload)

    assert error.value.status_code == 404
    assert error.value.code == "frame_not_found"
    assert not store.records
    assert store.pending.empty()


def test_unknown_job_status(store):
    with pytest.raises(jobs.JobError) as error:
        jobs.get_job_status(store, uuid4())

    assert error.value.status_code == 404


def test_unknown_job_result(store):
    with pytest.raises(jobs.JobError) as error:
        jobs.get_job_result(store, uuid4())

    assert error.value.status_code == 404


def test_queued_result_unavailable(
    store, settings, payload
):
    jobs.submit_job(store, settings, payload)

    with pytest.raises(jobs.JobError) as error:
        jobs.get_job_result(store, payload.job_id)

    assert error.value.status_code == 409


def test_status_snapshot(store, settings, payload):
    jobs.submit_job(store, settings, payload)

    snapshot = jobs.get_job_status(
        store,
        payload.job_id,
    )

    snapshot.status = JobState.failed

    actual = jobs.get_job_status(
        store,
        payload.job_id,
    )

    assert actual.status == JobState.queued


def test_successful_processing(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        successful_compare,
    )

    jobs.process_job(
        store,
        settings,
        payload.job_id,
    )

    status = jobs.get_job_status(
        store,
        payload.job_id,
    )
    result = jobs.get_job_result(
        store,
        payload.job_id,
    )

    assert status.status == JobState.done
    assert status.error is None
    assert result.status == "done"
    assert set(result.artifacts) == set(ArtifactKind)

    target = settings.artifacts_dir / str(
        payload.job_id
    )

    for kind in ArtifactKind:
        path = target / f"{kind.value}.png"

        assert path.is_file()
        assert cv2.imread(str(path)) is not None


def test_running_status(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

    def compare(**kwargs):
        status = jobs.get_job_status(
            store,
            payload.job_id,
        )

        assert status.status == JobState.running

        with pytest.raises(jobs.JobError) as error:
            jobs.get_job_result(
                store,
                payload.job_id,
            )

        assert error.value.status_code == 409

        return successful_compare(**kwargs)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        compare,
    )

    jobs.process_job(store, settings, payload.job_id)

    assert jobs.get_job_status(
        store,
        payload.job_id,
    ).status == JobState.done


def test_manual_alignment(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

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

    jobs.process_job(store, settings, payload.job_id)

    status = jobs.get_job_status(store, payload.job_id)
    result = jobs.get_job_result(store, payload.job_id)

    assert status.status == JobState.needs_manual_alignment
    assert status.error is None
    assert result.artifacts == []
    assert result.findings == []
    assert not list(settings.artifacts_dir.iterdir())


def test_processing_failure(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

    def compare(**kwargs):
        raise RuntimeError("Simulated CV failure")

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        compare,
    )

    jobs.process_job(store, settings, payload.job_id)

    status = jobs.get_job_status(store, payload.job_id)

    assert status.status == JobState.failed
    assert status.error is not None
    assert status.error.code == "processing_failed"

    with pytest.raises(jobs.JobError) as error:
        jobs.get_job_result(store, payload.job_id)

    assert error.value.status_code == 409


def test_source_removed_after_submission(
    store, settings, payload
):
    jobs.submit_job(store, settings, payload)

    path = settings.uploads_dir / str(
        payload.candidate_frame_id
    )
    path.unlink()

    jobs.process_job(store, settings, payload.job_id)

    status = jobs.get_job_status(store, payload.job_id)

    assert status.status == JobState.failed
    assert status.error is not None
    assert status.error.code == "frame_not_found"


def test_publication_failure(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        successful_compare,
    )

    def fail_publication(*args, **kwargs):
        raise OSError("Simulated write failure")

    monkeypatch.setattr(
        jobs.files,
        "publish_artifacts",
        fail_publication,
    )

    jobs.process_job(store, settings, payload.job_id)

    status = jobs.get_job_status(store, payload.job_id)

    assert status.status == JobState.failed
    assert status.error is not None
    assert store.records[payload.job_id].result is None


def test_incomplete_artifacts(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        successful_compare,
    )

    monkeypatch.setattr(
        jobs.files,
        "publish_artifacts",
        lambda *args: [ArtifactKind.reference],
    )

    jobs.process_job(store, settings, payload.job_id)

    status = jobs.get_job_status(store, payload.job_id)

    assert status.status == JobState.failed
    assert status.error is not None


def test_done_only_after_publication(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        successful_compare,
    )

    original_publish = jobs.files.publish_artifacts

    def publish(root, job_id, images):
        status = jobs.get_job_status(store, job_id)

        assert status.status == JobState.running

        artifacts = original_publish(
            root,
            job_id,
            images,
        )

        assert jobs.get_job_status(
            store,
            job_id,
        ).status == JobState.running

        return artifacts

    monkeypatch.setattr(
        jobs.files,
        "publish_artifacts",
        publish,
    )

    jobs.process_job(store, settings, payload.job_id)

    assert jobs.get_job_status(
        store,
        payload.job_id,
    ).status == JobState.done


def test_no_repeated_processing(
    store, settings, payload, monkeypatch
):
    jobs.submit_job(store, settings, payload)

    calls = []

    def compare(**kwargs):
        calls.append(1)
        return successful_compare(**kwargs)

    monkeypatch.setattr(
        jobs.pipeline,
        "compare",
        compare,
    )

    jobs.process_job(store, settings, payload.job_id)
    jobs.process_job(store, settings, payload.job_id)

    assert len(calls) == 1

    repeated = jobs.submit_job(
        store,
        settings,
        payload,
    )

    assert repeated.status == JobState.done


def test_fifo_queue(store, settings, payload):
    submitted = []

    for _ in range(3):
        item = payload.model_copy(
            update={"job_id": uuid4()}
        )

        jobs.submit_job(store, settings, item)
        submitted.append(item.job_id)

    actual = [
        store.pending.get_nowait()
        for _ in range(3)
    ]

    assert actual == submitted
