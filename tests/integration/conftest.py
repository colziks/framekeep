"""Изолированная схема PostgreSQL и HTTP-клиент бэкенда."""

import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from app.api.dependencies import get_ml_client, get_session
from app.config import get_settings
from app.db.session import make_session_factory
from app.main import app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateSchema, DropSchema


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
        factory = make_session_factory(get_settings())
        yield factory
        factory.kw["bind"].dispose()
    finally:
        with engine.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))
        engine.dispose()


@pytest.fixture
def client(sessions, ml_client, monkeypatch):
    def session_override():
        with sessions() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_session, session_override)
    monkeypatch.setitem(app.dependency_overrides, get_ml_client, lambda: ml_client)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def scene(client):
    response = client.post("/api/scenes", json={"title": "Сцена 1"})
    assert response.status_code == 201
    return response.json()
