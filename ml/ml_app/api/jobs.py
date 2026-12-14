"""Постановка задания, чтение состояния и получение результата."""

from uuid import UUID

from fastapi import APIRouter

from ..schemas import JobIn, JobResult, JobStatus
from .errors import unimplemented

router = APIRouter(prefix="/api/jobs")


@router.post("", status_code=202, operation_id="submit_job")


def submit_job(payload: JobIn) -> JobStatus:
    """Принимает идентификаторы задания и двух кадров.

    Args:
        payload: UUID задания и двух исходников на общем томе.
    Returns:
        Состояние принятого или уже зарегистрированного задания.
    Calls:
        jobs.submit_job.
    """
    # TODO
    unimplemented()


@router.get("/{job_id}", operation_id="get_job_status")
def get_job_status(job_id: UUID) -> JobStatus:
    """Отдаёт текущий статус задания.

    Args:
        job_id: UUID задания.
    Returns:
        Состояние и описание ошибки при failed.
    Calls:
        jobs.get_job_status.
    """
    # TODO
    unimplemented()


@router.get("/{job_id}/result", operation_id="get_job_result")
def get_job_result(job_id: UUID) -> JobResult:
    """Отдаёт результаты обработки кадров.

    Args:
        job_id: UUID задания.
    Returns:
        Диагностика, findings и виды артефактов.
    Calls:
        jobs.get_job_result.
    """
    # TODO
    unimplemented()
