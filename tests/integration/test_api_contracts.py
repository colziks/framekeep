from copy import deepcopy
from uuid import uuid4

import pytest
from app import schemas
from app.api.upload import TakeUpload
from app.main import app as backend
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.testclient import TestClient
from ml_app.main import app as ml
from openapi_spec_validator import validate
from pydantic import TypeAdapter


@pytest.mark.parametrize("app", [backend, ml], ids=["backend", "ml"])
def test_openapi_matches_registered_routes(app: FastAPI) -> None:
    client = TestClient(app)
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    validate(spec)

    runtime = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
    )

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


def _dto_contract(schema: dict, refs: dict) -> dict:
    if "$ref" in schema:
        schema = refs[schema["$ref"].rsplit("/", 1)[-1]] | schema
    result = {k: v for k, v in schema.items() if k not in {"$ref", "title", "description", "default"}}
    if "properties" in schema:
        result["properties"] = {k: _dto_contract(v, refs) for k, v in schema["properties"].items()}
        result["required"] = set(schema.get("required", []))
    for key in ("anyOf", "prefixItems"):
        if key in schema:
            result[key] = [_dto_contract(item, refs) for item in schema[key]]
    if isinstance(schema.get("items"), dict):
        result["items"] = _dto_contract(schema["items"], refs)
    if "prefixItems" in schema and schema.get("maxItems") == len(schema["prefixItems"]):
        result.setdefault("items", False)
    if "const" in result:
        result["enum"] = [result.pop("const")]
    if result.get("type") == "integer" and result.get("exclusiveMinimum") == 0:
        result["minimum"] = result.pop("exclusiveMinimum") + 1
    return result


def test_backend_dto_fields_match_openapi() -> None:
    spec = deepcopy(backend.openapi()["components"]["schemas"])
    runtime = get_openapi(title=backend.title, version=backend.version, routes=backend.routes)
    # Ошибки обрабатываются общим обработчиком, bbox описан в DTO как tuple.
    missing = spec.keys() - runtime["components"]["schemas"].keys()
    assert missing <= {"ErrorResponse", "ErrorDetail", "BoundingBox"}
    # Условия по статусам проверяются на ответах API в test_backend.py.
    spec["Comparison"].pop("allOf")
    for name, expected in spec.items():
        # FastAPI округляет верхнюю границу int64 при преобразовании в float.
        adapter = TypeAdapter(getattr(schemas, name))
        actual = adapter.json_schema(mode="validation" if name.endswith("In") else "serialization")
        refs = actual.pop("$defs", {})
        assert _dto_contract(actual, refs) == _dto_contract(expected, spec), name


def test_upload_matches_openapi() -> None:
    body = backend.openapi()["paths"]["/api/scenes/{scene_id}/takes"]["post"]["requestBody"]
    assert body["required"]
    expected = _dto_contract(body["content"]["multipart/form-data"]["schema"], {})
    actual = _dto_contract(TakeUpload.model_json_schema(), {})
    actual["properties"]["file"].pop("contentMediaType", None)
    # Отсутствие поля в multipart соответствует None в DTO.
    fields = expected["properties"]
    fields["timecode_ms"] = {"anyOf": [fields["timecode_ms"], {"type": "null"}]}
    assert actual == expected


def test_png_ranges_match_openapi() -> None:
    operation = backend.openapi()["paths"]["/api/comparisons/{comparison_id}/artifacts/{kind}"]["get"]
    headers = {p["name"]: p for p in operation["parameters"] if p["in"] == "header"}
    text = {"type": "string"}
    for name in ("Range", "If-Range"):
        assert not headers[name].get("required")
        assert headers[name]["schema"] == text

    responses = operation["responses"]
    for code in ("200", "206"):
        assert responses[code]["headers"]["Accept-Ranges"]["schema"] == {**text, "const": "bytes"}
    for code in ("206", "416"):
        assert responses[code]["headers"]["Content-Range"]["schema"] == text
    for media in ("image/png", "multipart/byteranges"):
        assert responses["206"]["content"][media]["schema"] == {**text, "format": "binary"}
    assert responses["400"]["content"]["text/plain"]["schema"] == text
    assert "content" not in responses["416"]


def test_ml_job_validates_uuid(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    request = {
        "job_id": str(uuid4()),
        "reference_frame_id": str(uuid4()),
        "candidate_frame_id": str(uuid4()),
    }

    with TestClient(ml) as client:
        response = client.post("/api/jobs", json=request)

        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "frame_not_found"

        response = client.post(
            "/api/jobs",
            json={**request, "job_id": "invalid"},
        )

        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "validation_error"
