"""Типизированный HTTP-клиент по ml/ml.yaml."""

from typing import Literal
from uuid import UUID

from httpx import Client, Response
from pydantic import BaseModel

from ..schemas import (
    Alignment,
    ArtifactKind,
    BoundingBox,
    ComparisonStatus,
    CoordinateSpace,
    ErrorResponse,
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
    response = client.post("/api/jobs", json=payload.model_dump(mode="json"))
    return _read_status(response, payload.job_id)


def get_job_status(client: Client, job_id: UUID) -> JobStatus | None:
    response = client.get(f"/api/jobs/{job_id}")
    return None if response.status_code == 404 else _read_status(response, job_id)


def get_job_result(client: Client, job_id: UUID) -> JobResult | None:
    response = client.get(f"/api/jobs/{job_id}/result")
    if response.status_code in (404, 409):
        # Между чтением статуса и результата ML мог перезапуститься.
        return None
    return JobResult.model_validate_json(_content(response))


def _content(response: Response) -> bytes:
    if response.is_client_error and response.status_code not in (408, 429):
        raise ValueError(f"ML отклонил запрос: HTTP {response.status_code}")
    return response.raise_for_status().content


def _read_status(response: Response, job_id: UUID) -> JobStatus:
    if response.status_code in (404, 409, 422):
        detail = ErrorResponse.model_validate_json(response.content).detail
        return JobStatus(job_id=job_id, status=ComparisonStatus.failed, error=JobFailure(**detail.model_dump()))
    status = JobStatus.model_validate_json(_content(response))
    if status.job_id != job_id or (status.status == ComparisonStatus.failed) != (status.error is not None):
        raise ValueError("Некорректный статус задания ML.")
    return status
