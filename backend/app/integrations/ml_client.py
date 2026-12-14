"""Типизированный HTTP-клиент по ml/ml.yaml."""

from typing import Literal
from uuid import UUID

from httpx import Client
from pydantic import BaseModel

from ..schemas import (
    Alignment,
    ArtifactKind,
    BoundingBox,
    ComparisonStatus,
    CoordinateSpace,
    FindingSource,
    FindingType,
    JobFailure,
    Ratio,
)


class JobIn(BaseModel):
    job_id: UUID
    reference_frame_id: UUID
    candidate_frame_id: UUID


class JobStatus(BaseModel):
    job_id: UUID
    status: ComparisonStatus
    error: JobFailure | None


class RawFinding(BaseModel):
    type: FindingType
    bbox_xywh: BoundingBox
    score: Ratio
    source: FindingSource


class JobResult(BaseModel):
    job_id: UUID
    status: Literal["done", "needs_manual_alignment"]
    algo_version: str
    alignment: Alignment
    coordinate_space: CoordinateSpace
    findings: list[RawFinding]
    artifacts: list[ArtifactKind]


def submit_job(client: Client, payload: JobIn) -> JobStatus:
    """Отправляет пару кадров на обработку.

    Args:
        client: HTTP-клиент с ML_BASE_URL и таймаутом.
        payload: UUID задания и двух исходников.
    Returns:
        Состояние принятого или повторно запрошенного задания.
    Calls:
        client.post к /api/jobs и JobStatus.model_validate.
    """
    # TODO
    raise NotImplementedError


def get_job_status(client: Client, job_id: UUID) -> JobStatus | None:
    """Запрашивает текущее состояние задания.

    Args:
        client: HTTP-клиент с ML_BASE_URL и таймаутом.
        job_id: UUID задания.
    Returns:
        Состояние или None для HTTP 404.
    Calls:
        client.get к /api/jobs/{job_id} и JobStatus.model_validate.
    """
    # TODO
    raise NotImplementedError


def get_job_result(client: Client, job_id: UUID) -> JobResult:
    """Получает результат завершённого задания.

    Args:
        client: HTTP-клиент с ML_BASE_URL и таймаутом.
        job_id: UUID задания.
    Returns:
        Диагностика, замечания и виды доступных рабочих PNG.
    Calls:
        client.get к /api/jobs/{job_id}/result и JobResult.model_validate.
    """
    # TODO
    raise NotImplementedError
