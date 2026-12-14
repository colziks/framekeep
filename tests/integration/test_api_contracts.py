from uuid import uuid4

import pytest
from app.main import app as backend
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.testclient import TestClient
from ml_app.main import app as ml
from openapi_spec_validator import validate


@pytest.mark.parametrize("app", [backend, ml], ids=["backend", "ml"])
def test_openapi_matches_registered_routes(app: FastAPI) -> None:
    client = TestClient(app)
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    validate(spec)

    runtime = get_openapi(title=app.title, version=app.version, routes=app.routes)
    registered = {
        (path, method): operation["operationId"]
        for path, methods in runtime["paths"].items()
        for method, operation in methods.items()
    }
    specified = {
        (path, method): operation["operationId"]
        for path, methods in spec["paths"].items()
        for method, operation in methods.items()
    }
    assert registered == specified
    assert client.get("/health").json()["status"] == "ok"


def test_backend_upload_stub_accepts_multipart() -> None:
    response = TestClient(backend).post(
        f"/api/scenes/{uuid4()}/takes",
        files={"file": ("sample.png", b"frame", "image/png")},
        data={"timecode_ms": "10"},
    )
    assert response.status_code == 501
    assert response.json()["detail"]["code"] == "not_implemented"


def test_ml_job_stub_validates_uuid() -> None:
    client = TestClient(ml)
    request = {
        "job_id": str(uuid4()),
        "reference_frame_id": str(uuid4()),
        "candidate_frame_id": str(uuid4()),
    }
    assert client.post("/api/jobs", json=request).status_code == 501
    response = client.post("/api/jobs", json={**request, "job_id": "invalid"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "validation_error"
