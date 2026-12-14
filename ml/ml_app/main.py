"""Сборка HTTP-приложения ML."""

from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from .api import health, jobs
from .api.errors import validation_error

app = FastAPI(title="Framekeep ML API", version="0.1.0")
app.add_exception_handler(RequestValidationError, validation_error)
app.include_router(health.router)
app.include_router(jobs.router)


def read_openapi() -> dict[str, Any]:
    """Загружает ml.yaml через safe_load и возвращает опубликованный HTTP-контракт."""
    spec_path = Path(__file__).resolve().parents[1] / "ml.yaml"
    return yaml.safe_load(spec_path.read_text(encoding="utf-8"))


app.openapi = read_openapi
