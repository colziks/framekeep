"""Постановка задания, чтение состояния и получение результата."""

from typing import NoReturn
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request

from .. import jobs
from ..config import Settings
from ..schemas import JobIn, JobResult, JobStatus

router = APIRouter(prefix="/api/jobs")


def get_store(request: Request) -> jobs.JobStore:
    """Возвращает общее хранилище заданий ML-процесса."""
    return request.app.state.job_store


def get_ml_settings(request: Request) -> Settings:
    """Возвращает настройки текущего ML-процесса."""
    return request.app.state.ml_settings


def raise_http_error(error: jobs.JobError) -> NoReturn:
    """Преобразует доменную ошибку в HTTP-ответ."""
    raise HTTPException(
        status_code=error.status_code,
        detail={
            "code": error.code,
            "message": error.message,
        },
    ) from error


@router.post(
    "",
    status_code=202,
    operation_id="submit_job",
)
def submit_job(
    payload: JobIn,
    request: Request,
) -> JobStatus:
    """Принимает идентификаторы задания и двух кадров."""

    store = get_store(request)
    settings = get_ml_settings(request)

    try:
        return jobs.submit_job(
            store,
            settings,
            payload,
        )
    except jobs.JobError as error:
        raise_http_error(error)


@router.get(
    "/{job_id}",
    operation_id="get_job_status",
)
def get_job_status(
    job_id: UUID,
    request: Request,
) -> JobStatus:
    """Отдаёт текущий статус задания."""

    store = get_store(request)

    try:
        return jobs.get_job_status(
            store,
            job_id,
        )
    except jobs.JobError as error:
        raise_http_error(error)


@router.get(
    "/{job_id}/result",
    operation_id="get_job_result",
)
def get_job_result(
    job_id: UUID,
    request: Request,
) -> JobResult:
    """Отдаёт результаты обработки кадров."""

    store = get_store(request)

    try:
        return jobs.get_job_result(
            store,
            job_id,
        )
    except jobs.JobError as error:
        raise_http_error(error)
