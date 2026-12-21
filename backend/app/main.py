"""Сборка HTTP-приложения Backend."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from httpx import Client

from .api import comparisons, health, review, scenes
from .api.errors import service_error, validation_error
from .config import get_settings
from .errors import ServiceError


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    with Client(base_url=get_settings().ml_base_url, timeout=3.0, trust_env=False) as client:
        app.state.ml_client = client
        yield


app = FastAPI(title="Framekeep Backend API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_exception_handler(RequestValidationError, validation_error)
app.add_exception_handler(ServiceError, service_error)
app.include_router(health.router)
app.include_router(scenes.router)
app.include_router(comparisons.router)
app.include_router(review.router)


def read_openapi() -> dict[str, Any]:
    """Загружает backend.yaml через safe_load и возвращает опубликованный HTTP-контракт."""
    spec_path = Path(__file__).resolve().parents[1] / "backend.yaml"
    return yaml.safe_load(spec_path.read_text(encoding="utf-8"))


app.openapi = read_openapi
