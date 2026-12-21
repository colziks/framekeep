"""Публичный сценарий с PostgreSQL и заранее заданным результатом анализа."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from app.config import get_settings
from app.db.models import ComparisonRow, FindingRow, FrameRow, TakeRow
from app.integrations.ml_client import JobResult, RawFinding
from app.main import app
from app.repositories import scene_repo
from app.schemas import Alignment, ArtifactKind, Comparison, CoordinateSpace
from app.services.comparison_service import get_artifact
from httpx import (
    ASGITransport,
    AsyncClient,
    Client,
    ConnectError,
    MockTransport,
    ReadTimeout,
    Response,
)
from jsonschema import Draft202012Validator
from sqlalchemy import event, select
from sqlalchemy.exc import SQLAlchemyError

from tests.fixtures.backend import compare, upload
from tests.fixtures.images import image_bytes

_MULTIPART_HEADERS = {"Content-Type": "multipart/form-data; boundary=test"}
_FILE_PART = b'--test\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'


@pytest.fixture
def ml_handler():
    return Mock(return_value=Response(503))


@pytest.fixture
def ml_client(ml_handler):
    with Client(base_url="http://ml", transport=MockTransport(ml_handler)) as client:
        yield client


@pytest.fixture
def comparison_id(client, scene):
    frames = [upload(client, scene, image_bytes()).json() for _ in range(2)]
    assert frames[0]["take_id"] != frames[1]["take_id"]
    response = compare(client, frames[0]["id"], frames[1]["id"])
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    return UUID(response.json()["comparison_id"])


def _status(job_id, status, error=None):
    return Response(200, json={"job_id": str(job_id), "status": status, "error": error})


def _result(job_id, *, manual=False):
    finding = RawFinding(type="moved", bbox_xywh=(1, 2, 3, 4), score=0.9, source="ssim")
    return JobResult(
        job_id=job_id,
        status="needs_manual_alignment" if manual else "done",
        algo_version="test",
        alignment=Alignment(
            method="test",
            status="needs_manual_alignment" if manual else "ok",
            inliers=5,
            inlier_ratio=0.5,
            coverage=0.7,
        ),
        coordinate_space=CoordinateSpace(width=16, height=12, scale_to_original=1.0),
        findings=[] if manual else [finding],
        artifacts=[] if manual else list(ArtifactKind),
    ).model_dump(mode="json")


def _check_schema(response, name):
    spec = app.openapi()
    validator = Draft202012Validator(
        {"components": spec["components"], "$ref": f"#/components/schemas/{name}"}
    )
    validator.validate(response.json())


def _assert_no_uploads(sessions, tmp_path):
    assert not list((tmp_path / "uploads").glob("*"))
    with sessions() as session:
        assert session.scalar(select(TakeRow)) is None
        assert session.scalar(select(FrameRow)) is None


@pytest.mark.parametrize(("timecode", "expected"), [("10", 10), ("0", 0), ("", None)])
def test_scene_and_upload(client, scene, tmp_path, timecode, expected):
    assert client.get("/api/scenes").json() == [scene]
    data = image_bytes()
    response = upload(client, scene, data, timecode_ms=timecode)
    assert response.status_code == 201
    _check_schema(response, "Frame")
    frame = response.json()
    assert (frame["width"], frame["height"], frame["timecode_ms"]) == (16, 12, expected)
    assert (tmp_path / "uploads" / frame["id"]).read_bytes() == data


def test_rejected_uploads(client, scene, sessions, tmp_path):
    for data, status in [(b"fake", 415), (image_bytes()[:-12], 415), (b"x" * (1024**2 + 1), 413)]:
        response = upload(client, scene, data)
        assert response.status_code == status
        _check_schema(response, "ErrorResponse")
    for value in (-1, 2**63):
        assert upload(client, scene, image_bytes(), timecode_ms=value).status_code == 422
    assert upload(client, {"id": uuid4()}, image_bytes()).status_code == 404
    _assert_no_uploads(sessions, tmp_path)


def test_upload_at_limit_excludes_multipart_headers(client, scene, monkeypatch):
    data = image_bytes()
    settings = replace(get_settings(), max_upload_bytes=len(data))
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    assert upload(client, scene, data, timecode_ms=0).status_code == 201
    assert upload(client, scene, data + b"x").status_code == 413


def test_incomplete_multipart_rejected(client, scene, sessions, tmp_path):
    timecode = b'\r\n--test\r\nContent-Disposition: form-data; name="timecode_ms"\r\n\r\n314'
    response = client.post(
        f"/api/scenes/{scene['id']}/takes",
        headers=_MULTIPART_HEADERS,
        content=_FILE_PART + image_bytes() + timecode,
    )
    assert response.status_code == 422
    _check_schema(response, "ErrorResponse")
    _assert_no_uploads(sessions, tmp_path)


@pytest.mark.anyio
async def test_upload_stops_before_reading_entire_body(scene):
    async def chunks():
        yield _FILE_PART
        yield b"x" * (1024**2 + 1)
        pytest.fail("После превышения лимита тело запроса не должно дочитываться")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            f"/api/scenes/{scene['id']}/takes",
            headers=_MULTIPART_HEADERS,
            content=chunks(),
        )
    assert response.status_code == 413
    _check_schema(response, "ErrorResponse")


def _database_unavailable(*_args):
    raise SQLAlchemyError("database unavailable")


def test_insert_failure_removes_upload_while_db_unavailable(client, scene, sessions, tmp_path, monkeypatch):
    event.listen(sessions, "before_flush", _database_unavailable, once=True)
    monkeypatch.setattr(scene_repo, "get_frame_scene_id", _database_unavailable)
    with pytest.raises(SQLAlchemyError, match="database unavailable"):
        upload(client, scene, image_bytes())
    _assert_no_uploads(sessions, tmp_path)


def test_rollback_removes_upload(client, scene, sessions, tmp_path):
    @event.listens_for(sessions, "before_commit", once=True)
    def fail_commit(_session):
        raise RuntimeError("commit failed")

    with pytest.raises(RuntimeError, match="commit failed"):
        upload(client, scene, image_bytes())
    _assert_no_uploads(sessions, tmp_path)


@pytest.mark.parametrize("can_verify", [True, False])
def test_lost_commit_confirmation_preserves_file(client, scene, sessions, tmp_path, monkeypatch, can_verify):
    if not can_verify:
        monkeypatch.setattr(scene_repo, "get_frame_scene_id", _database_unavailable)

    @event.listens_for(sessions, "after_commit", once=True)
    def lose_confirmation(_session):
        raise RuntimeError("lost confirmation")

    data = image_bytes()
    with pytest.raises(RuntimeError, match="lost confirmation"):
        upload(client, scene, data)
    with sessions() as session:
        frame_id = session.scalar(select(FrameRow.id))
        assert frame_id is not None
        assert (tmp_path / "uploads" / str(frame_id)).read_bytes() == data


def test_invalid_pair(client, scene):
    other = client.post("/api/scenes", json={"title": "Другая сцена"}).json()
    a, b = [upload(client, s, image_bytes()).json()["id"] for s in (scene, other)]
    assert compare(client, a, a).status_code == 422
    assert compare(client, a, b).status_code == 422
    assert compare(client, a, str(uuid4())).status_code == 404


def test_unavailable_results(client, comparison_id, sessions):
    url = f"/api/comparisons/{comparison_id}"
    for status in ("queued", "running", "failed"):
        with sessions.begin() as session:
            row = session.get(ComparisonRow, comparison_id)
            row.status = status
            if status == "failed":
                row.error = {"code": "analysis_failed", "message": "Сравнение не удалось"}
        response = client.get(url)
        assert response.json()["status"] == status
        _check_schema(response, "Comparison")
        assert client.get(f"{url}/report").status_code == 409
        assert client.get(f"{url}/artifacts/reference").status_code == 404
    assert client.get(f"/api/comparisons/{uuid4()}").status_code == 404
    assert client.patch(f"/api/findings/{uuid4()}/review", json={"status": "pending"}).status_code == 404


def test_resubmit_and_retry(client, scene, sessions, ml_handler):
    frames = [upload(client, scene, image_bytes()).json()["id"] for _ in range(2)]

    def offline(request):
        job = json.loads(request.content)
        assert sessions.kw["bind"].pool.checkedout() == 0
        with sessions() as session:
            assert session.get(ComparisonRow, UUID(job["job_id"])).status == "queued"
        raise ConnectError("ML offline")

    ml_handler.side_effect = offline
    created = compare(client, *frames).json()
    job_id = created["comparison_id"]
    assert created["status"] == "queued"
    url = f"/api/comparisons/{job_id}"
    ml_handler.side_effect = [
        Response(404), _status(job_id, "running"),
        ReadTimeout("timeout"), Response(503),
        _status(job_id, "done"), Response(409),
        _status(job_id, "done"), Response(404),
        Response(404), _status(job_id, "queued"),
        _status(job_id, "done"), Response(200, json=_result(job_id)),
    ]
    for expected in ["running"] * 5 + ["queued", "done"]:
        assert client.get(url).json()["status"] == expected
    requests = [call.args[0] for call in ml_handler.call_args_list]
    payload = {"job_id": job_id, "reference_frame_id": frames[0], "candidate_frame_id": frames[1]}
    assert [json.loads(r.content) for r in requests if r.method == "POST"] == [payload] * 3
    assert {r.url.path for r in requests} == {"/api/jobs", f"/api/jobs/{job_id}", f"/api/jobs/{job_id}/result"}


@pytest.mark.parametrize(("code", "reason"), [(404, "frame_not_found"), (409, "job_conflict"), (422, "invalid")])
def test_rejected_submission(client, scene, ml_handler, code, reason):
    frames = [upload(client, scene, image_bytes()).json()["id"] for _ in range(2)]
    error = {"code": reason, "message": "Ошибка отправки"}
    ml_handler.return_value = Response(code, json={"detail": error})
    body = compare(client, *frames).json()
    assert body["status"] == "failed" and body["error"] == error
    assert client.get(f"/api/comparisons/{body['comparison_id']}").json() == body
    ml_handler.assert_called_once()


def test_failed_job(client, comparison_id, ml_handler):
    error = {"code": "analysis_failed", "message": "Сравнение не удалось"}
    ml_handler.side_effect = [_status(comparison_id, "failed", error)]
    url = f"/api/comparisons/{comparison_id}"
    body = client.get(url).json()
    assert body["status"] == "failed" and body["error"] == error
    assert client.get(url).json() == body
    assert client.get(f"{url}/report").status_code == 409


@pytest.mark.parametrize("bad", ["json", "job_id", "error", "result_id", "status", "artifacts"])
def test_invalid_ml_response(client, comparison_id, ml_handler, bad):
    result = _result(comparison_id)
    if bad == "result_id":
        result["job_id"] = str(uuid4())
    if bad == "status":
        result["status"] = "needs_manual_alignment"
    if bad == "artifacts":
        result["artifacts"].pop()
    status = {
        "json": Response(200, content=b"{"),
        "job_id": _status(uuid4(), "done"),
        "error": _status(comparison_id, "failed"),
    }.get(bad, _status(comparison_id, "done"))
    ml_handler.side_effect = [status, Response(200, json=result)]
    url = f"/api/comparisons/{comparison_id}"
    body = client.get(url).json()
    assert body["status"] == "failed" and body["error"]["code"] == "invalid_ml_response"
    assert body["findings"] == [] and body["artifacts"] is None
    assert client.get(url).json() == body


def test_manual_alignment(client, comparison_id, ml_handler):
    result = _result(comparison_id, manual=True)
    ml_handler.side_effect = [_status(comparison_id, result["status"]), Response(200, json=result)]
    url = f"/api/comparisons/{comparison_id}"
    assert client.get(url).json()["status"] == "needs_manual_alignment"
    response = client.get(f"{url}/report")
    _check_schema(response, "ComparisonReport")
    assert response.json()["comparison"]["status"] == "needs_manual_alignment"
    assert response.json()["summary"] == {"pending": 0, "accepted": 0, "rejected": 0}


def test_result_rollback_and_retry(client, comparison_id, sessions, ml_handler):
    url = f"/api/comparisons/{comparison_id}"
    ml_handler.side_effect = [
        _status(comparison_id, "done"), Response(200, json=_result(comparison_id)),
    ] * 2
    event.listen(sessions, "after_flush", _database_unavailable, once=True)
    with pytest.raises(SQLAlchemyError, match="database unavailable"):
        client.get(url)
    with sessions() as session:
        assert session.get(ComparisonRow, comparison_id).status == "queued"
        assert session.scalar(select(FindingRow)) is None
    result = client.get(url).json()
    assert result["status"] == "done" and len(result["findings"]) == 1


def test_concurrent_result(client, comparison_id, ml_handler):
    result = _result(comparison_id)
    barrier = Barrier(2, timeout=5)

    def serve(request):
        if request.url.path.endswith("/result"):
            barrier.wait()
            return Response(200, json=result)
        return _status(comparison_id, "done")

    ml_handler.side_effect = serve
    url = f"/api/comparisons/{comparison_id}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(client.get, [url, url])
    response = client.get(url)
    assert first.json() == second.json() == response.json()
    _check_schema(response, "Comparison")
    (finding,) = response.json()["findings"]
    assert finding["bbox_xywh"] == [1, 2, 3, 4]
    assert finding["review_status"] == "pending"


def test_result_from_before_ml_restart_is_ignored(client, comparison_id, ml_handler):
    url = f"/api/comparisons/{comparison_id}"
    waiting, release = Event(), Event()
    old = _result(comparison_id)
    new = _result(comparison_id)
    new["coordinate_space"]["width"] = 32

    def serve(request):
        if request.method == "POST":
            return _status(comparison_id, "queued")
        if request.url.path.endswith("/result"):
            if release.is_set():
                return Response(200, json=new)
            waiting.set()
            assert release.wait(timeout=5)
            return Response(200, json=old)
        if waiting.is_set() and not release.is_set():
            return Response(404)
        return _status(comparison_id, "done")

    ml_handler.side_effect = serve
    with ThreadPoolExecutor(max_workers=1) as pool:
        late = pool.submit(client.get, url)
        assert waiting.wait(timeout=5)
        assert client.get(url).json()["status"] == "queued"
        release.set()
        assert late.result().json()["status"] == "queued"
    assert client.get(url).json()["coordinate_space"] == new["coordinate_space"]


@pytest.mark.parametrize("submitted", [False, True])
def test_poll_during_resubmission(client, comparison_id, ml_handler, submitted):
    url = f"/api/comparisons/{comparison_id}"
    ml_handler.return_value = _status(comparison_id, "running")
    assert client.get(url).json()["status"] == "running"
    waiting, release = Event(), Event()
    after_restart = [_status(comparison_id, "queued"), _status(comparison_id, "running")]
    statuses = iter([Response(404), *(after_restart if submitted else [Response(404)])])

    def serve(request):
        if request.method == "GET":
            return next(statuses)
        assert not waiting.is_set(), "Одновременная отправка одного задания"
        waiting.set()
        assert release.wait(timeout=5)
        return _status(comparison_id, "queued")

    ml_handler.side_effect = serve
    with ThreadPoolExecutor(max_workers=1) as pool:
        retry = pool.submit(client.get, url)
        assert waiting.wait(timeout=5)
        try:
            if submitted:
                # Новая очередь перешла к обработке до доставки ответа на POST.
                assert client.get(url).json()["status"] == "queued"
            expected = "running" if submitted else "queued"
            assert client.get(url).json()["status"] == expected
        finally:
            release.set()
        assert retry.result().json()["status"] == expected


@pytest.fixture
def completed(client, comparison_id, ml_handler):
    ml_handler.side_effect = [
        _status(comparison_id, "done"), Response(200, json=_result(comparison_id)),
    ]
    return Comparison.model_validate(client.get(f"/api/comparisons/{comparison_id}").json())


def test_png_artifacts(client, completed, tmp_path):
    root = tmp_path / "artifacts" / str(completed.comparison_id)
    root.mkdir(parents=True)
    for kind in ArtifactKind:
        link = getattr(completed.artifacts, kind)
        assert client.get(link).status_code == 404
        (root / f"{kind}.png").write_bytes(image_bytes())
        png = client.get(link)
        assert png.headers["content-type"] == "image/png"
        assert png.content == image_bytes()


@pytest.fixture
def reference_png(completed, tmp_path):
    root = tmp_path / "artifacts" / str(completed.comparison_id)
    root.mkdir(parents=True)
    (root / "reference.png").write_bytes(image_bytes())
    return completed


def test_artifact_releases_connection_before_sending(sessions, reference_png):
    with sessions() as session:
        get_artifact(session, get_settings(), reference_png.comparison_id, ArtifactKind.reference)
        assert not session.in_transaction()


def test_png_ranges(client, reference_png):
    data = image_bytes()
    url = reference_png.artifacts.reference
    part = client.get(url, headers={"Range": "bytes=0-15"})
    assert part.status_code == 206
    assert part.headers["accept-ranges"] == "bytes"
    assert part.headers["content-type"] == "image/png"
    assert part.headers["content-range"] == f"bytes 0-15/{len(data)}"
    assert part.content == data[:16]
    multi = client.get(url, headers={"Range": "bytes=0-7,16-23"})
    assert multi.status_code == 206
    assert multi.headers["content-type"].startswith("multipart/byteranges")
    assert client.get(url, headers={"Range": "bytes=0-7", "If-Range": '"stale"'}).content == data
    invalid = client.get(url, headers={"Range": "invalid"})
    assert invalid.status_code == 400
    assert invalid.headers["content-type"].startswith("text/plain")
    beyond = client.get(url, headers={"Range": f"bytes={len(data)}-"})
    assert beyond.status_code == 416
    assert beyond.headers["content-range"] == f"bytes */{len(data)}"
    assert beyond.content == b""


@pytest.mark.parametrize("late_status", ["done", "running", "failed", "queued", "timeout", "missing"])
def test_review_survives_late_response(client, comparison_id, ml_handler, late_status):
    url = f"/api/comparisons/{comparison_id}"
    waiting, release = Event(), Event()
    result = _result(comparison_id)

    def serve(request):
        assert request.method == "GET", "Завершённое сравнение повторно отправлено в ML"
        if request.url.path.endswith("/result"):
            return Response(200, json=result)
        if not waiting.is_set():
            waiting.set()
            assert release.wait(timeout=5)
            if late_status == "timeout":
                raise ReadTimeout("timeout")
            if late_status == "missing":
                return Response(404)
            error = {"code": "analysis_failed", "message": "Ошибка"} if late_status == "failed" else None
            return _status(comparison_id, late_status, error)
        return _status(comparison_id, "done")

    ml_handler.side_effect = serve
    with ThreadPoolExecutor(max_workers=1) as pool:
        late = pool.submit(client.get, url)
        assert waiting.wait(timeout=5)
        (finding,) = client.get(url).json()["findings"]
        review = f"/api/findings/{finding['id']}/review"
        accepted = client.patch(review, json={"status": "accepted", "comment": "Вижу отличие"}).json()
        release.set()
        assert late.result().json()["findings"] == [accepted]
    assert accepted["comment"] == "Вижу отличие"
    report = client.get(f"{url}/report")
    _check_schema(report, "ComparisonReport")
    assert report.json()["comparison"]["findings"] == [accepted]
    assert report.json()["summary"] == {"pending": 0, "accepted": 1, "rejected": 0}
    assert client.patch(review, json={"status": "rejected"}).json()["comment"] is None
    assert client.get(f"{url}/report").json()["summary"]["rejected"] == 1


def test_rejects_nul_in_text_fields(client):
    for field in ("title", "description"):
        response = client.post("/api/scenes", json={"title": "Сцена", field: "a\0b"})
        assert response.status_code == 422
    response = client.patch(f"/api/findings/{uuid4()}/review", json={"status": "accepted", "comment": "a\0b"})
    assert response.status_code == 422
    _check_schema(response, "ErrorResponse")
