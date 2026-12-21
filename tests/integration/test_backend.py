"""Публичный сценарий с PostgreSQL и заранее заданным результатом анализа."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from app.api.dependencies import get_session
from app.config import get_settings
from app.db.models import ComparisonRow, FrameRow, TakeRow
from app.db.session import make_session_factory
from app.integrations.ml_client import JobResult, RawFinding
from app.main import app
from app.repositories import scene_repo
from app.schemas import Alignment, ArtifactKind, CoordinateSpace
from app.services.comparison_service import get_artifact, save_result
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from jsonschema import Draft202012Validator
from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.schema import CreateSchema, DropSchema

from tests.fixtures.images import image_bytes

_MULTIPART_HEADERS = {"Content-Type": "multipart/form-data; boundary=test"}
_FILE_PART = b'--test\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'


@pytest.fixture
def sessions(monkeypatch, tmp_path):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Для интеграционных тестов нужен TEST_DATABASE_URL с PostgreSQL")
    schema = f"test_{uuid4().hex}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(CreateSchema(schema))
    test_url = make_url(url).update_query_dict({"options": f"-csearch_path={schema}"})
    monkeypatch.setenv("DATABASE_URL", test_url.render_as_string(hide_password=False))
    monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    try:
        command.upgrade(Config(Path(__file__).parents[2] / "backend/alembic.ini"), "head")
        yield make_session_factory(get_settings())
    finally:
        with engine.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))
        engine.dispose()


@pytest.fixture
def client(sessions, monkeypatch):
    def session_override():
        with sessions() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_session, session_override)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def scene(client):
    response = client.post("/api/scenes", json={"title": "Сцена 1"})
    assert response.status_code == 201
    return response.json()


def _upload(client, scene, data, **fields):
    return client.post(
        f"/api/scenes/{scene['id']}/takes",
        files={"file": ("sample.png", data, "image/png")},
        data=fields,
    )


def _compare(client, reference, candidate):
    return client.post(
        "/api/comparisons",
        json={"reference_frame_id": reference, "candidate_frame_id": candidate},
    )


@pytest.fixture
def comparison_id(client, scene):
    frames = [_upload(client, scene, image_bytes()).json() for _ in range(2)]
    assert frames[0]["take_id"] != frames[1]["take_id"]
    response = _compare(client, frames[0]["id"], frames[1]["id"])
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    return UUID(response.json()["comparison_id"])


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
    )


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
    response = _upload(client, scene, data, timecode_ms=timecode)
    assert response.status_code == 201
    _check_schema(response, "Frame")
    frame = response.json()
    assert (frame["width"], frame["height"], frame["timecode_ms"]) == (16, 12, expected)
    assert (tmp_path / "uploads" / frame["id"]).read_bytes() == data


def test_rejected_uploads(client, scene, sessions, tmp_path):
    for data, status in [(b"fake", 415), (image_bytes()[:-12], 415), (b"x" * (1024**2 + 1), 413)]:
        response = _upload(client, scene, data)
        assert response.status_code == status
        _check_schema(response, "ErrorResponse")
    for value in (-1, 2**63):
        assert _upload(client, scene, image_bytes(), timecode_ms=value).status_code == 422
    assert _upload(client, {"id": uuid4()}, image_bytes()).status_code == 404
    _assert_no_uploads(sessions, tmp_path)


def test_upload_at_limit_excludes_multipart_headers(client, scene, monkeypatch):
    data = image_bytes()
    settings = replace(get_settings(), max_upload_bytes=len(data))
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    assert _upload(client, scene, data, timecode_ms=0).status_code == 201
    assert _upload(client, scene, data + b"x").status_code == 413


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
        _upload(client, scene, image_bytes())
    _assert_no_uploads(sessions, tmp_path)


def test_rollback_removes_upload(client, scene, sessions, tmp_path):
    @event.listens_for(sessions, "before_commit", once=True)
    def fail_commit(_session):
        raise RuntimeError("commit failed")

    with pytest.raises(RuntimeError, match="commit failed"):
        _upload(client, scene, image_bytes())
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
        _upload(client, scene, data)
    with sessions() as session:
        frame_id = session.scalar(select(FrameRow.id))
        assert frame_id is not None
        assert (tmp_path / "uploads" / str(frame_id)).read_bytes() == data


def test_invalid_pair(client, scene):
    other = client.post("/api/scenes", json={"title": "Другая сцена"}).json()
    a, b = [_upload(client, s, image_bytes()).json()["id"] for s in (scene, other)]
    assert _compare(client, a, a).status_code == 422
    assert _compare(client, a, b).status_code == 422
    assert _compare(client, a, str(uuid4())).status_code == 404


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


def test_manual_alignment(client, comparison_id, sessions):
    with sessions() as session:
        save_result(session, comparison_id, _result(comparison_id, manual=True))
    response = client.get(f"/api/comparisons/{comparison_id}/report")
    _check_schema(response, "ComparisonReport")
    assert response.json()["comparison"]["status"] == "needs_manual_alignment"
    assert response.json()["summary"] == {"pending": 0, "accepted": 0, "rejected": 0}


def test_concurrent_result(client, comparison_id, sessions):
    result = _result(comparison_id)
    barrier = Barrier(2, timeout=5)

    def save():
        with sessions() as session:
            barrier.wait()
            return save_result(session, comparison_id, result)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(save) for _ in range(2)]
        assert first.result() == second.result()

    url = f"/api/comparisons/{comparison_id}"
    response = client.get(url)
    _check_schema(response, "Comparison")
    comparison = response.json()
    (finding,) = comparison["findings"]
    assert finding["bbox_xywh"] == [1, 2, 3, 4]
    assert finding["review_status"] == "pending"


@pytest.fixture
def completed(comparison_id, sessions):
    with sessions() as session:
        return save_result(session, comparison_id, _result(comparison_id))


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


def test_review_survives_repeat_and_report_is_current(client, completed, sessions):
    comparison_id = completed.comparison_id
    url = f"/api/comparisons/{comparison_id}"
    review = f"/api/findings/{completed.findings[0].id}/review"
    accepted = client.patch(review, json={"status": "accepted", "comment": "Вижу отличие"}).json()
    assert accepted["comment"] == "Вижу отличие"
    with sessions() as session:
        save_result(session, comparison_id, _result(comparison_id))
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
