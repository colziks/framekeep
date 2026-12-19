from copy import deepcopy
from uuid import uuid4

import pytest
from app import schemas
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
