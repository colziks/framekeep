"""Сборка HTTP-приложения ML."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.concurrency import run_in_threadpool

from . import jobs as job_service
from .api import health, jobs
from .api.errors import validation_error
from .config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Управляет запуском и остановкой ML-обработчика."""

    settings = get_settings()
    store = job_service.JobStore()

    app.state.ml_settings = settings
    app.state.job_store = store

    worker = Thread(
        target=job_service.run_worker,
        args=(store, settings),
        name="ml-worker",
        daemon=True,
    )

    worker.start()

    try:
        yield
    finally:
        store.pending.put(None)
        await run_in_threadpool(worker.join)


app = FastAPI(
    title="Framekeep ML API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_exception_handler(
    RequestValidationError,
    validation_error,
)

app.include_router(health.router)
app.include_router(jobs.router)


def read_openapi() -> dict[str, Any]:
    """Загружает опубликованный HTTP-контракт ml.yaml."""

    spec_path = Path(__file__).resolve().parents[1] / "ml.yaml"

    return yaml.safe_load(
        spec_path.read_text(encoding="utf-8")
    )


app.openapi = read_openapi
