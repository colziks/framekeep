"""Создание сравнений, сохранение результатов и выдача отчётов."""

import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from httpx import Client, HTTPError
from sqlalchemy.orm import Session

from ..config import Settings
from ..db.models import ComparisonRow, FindingRow
from ..errors import InvalidRequest, NotFound, ReportNotReady
from ..integrations import ml_client, storage
from ..integrations.ml_client import JobIn, JobResult, JobStatus
from ..repositories import comparison_repo, scene_repo
from ..schemas import (
    AlignmentStatus,
    ArtifactKind,
    ArtifactLinks,
    Comparison,
    ComparisonIn,
    ComparisonReport,
    ComparisonStatus,
    Finding,
    JobFailure,
    ReportSummary,
    ReviewStatus,
)

logger = logging.getLogger(__name__)
_PENDING = (ComparisonStatus.queued, ComparisonStatus.running)
_WITH_RESULT = (ComparisonStatus.done, ComparisonStatus.needs_manual_alignment)
_retry_lock = Lock()
_retrying: set[UUID] = set()


def create_comparison(session: Session, payload: ComparisonIn, ml: Client) -> Comparison:
    if payload.reference_frame_id == payload.candidate_frame_id:
        raise InvalidRequest("Для сравнения нужны два разных кадра.")
    with session.begin():
        reference_scene = scene_repo.get_frame_scene_id(session, payload.reference_frame_id)
        candidate_scene = scene_repo.get_frame_scene_id(session, payload.candidate_frame_id)
        if reference_scene is None or candidate_scene is None:
            raise NotFound("Один из кадров не найден.")
        if reference_scene != candidate_scene:
            raise InvalidRequest("Кадры должны принадлежать одной сцене.")

        row = ComparisonRow(id=uuid4(), status=ComparisonStatus.queued, **payload.model_dump())
        comparison_repo.insert_comparison(session, row)
        comparison = _to_comparison(session, row)
        attempt = row.ml_attempt
    return _sync_comparison(session, ml, comparison, attempt, submit=True)


def get_comparison(session: Session, comparison_id: UUID, ml: Client) -> Comparison:
    with session.begin():
        row = _require_comparison(session, comparison_id)
        comparison = _to_comparison(session, row)
        attempt = row.ml_attempt
    if comparison.status not in _PENDING:
        return comparison
    return _sync_comparison(session, ml, comparison, attempt)


def _sync_comparison(
    session: Session, ml: Client, comparison: Comparison, attempt: int, *, submit: bool = False,
) -> Comparison:
    """На время HTTP-запросов к ML освобождаем соединение с БД."""
    job_id = comparison.comparison_id
    try:
        job = _submit_job(ml, comparison) if submit else ml_client.get_job_status(ml, job_id)
        if job is None:
            attempt += 1
            job = _retry_job(session, ml, comparison, attempt)
        if job is not None and job.status in _WITH_RESULT:
            result = ml_client.get_job_result(ml, job_id)
            if result is not None:
                _validate_result(job, result)
            job = result
    except HTTPError as exc:
        logger.warning("ML недоступен для сравнения %s: %s", job_id, exc)
        job = None
    except ValueError:
        logger.exception("Некорректный ответ ML для сравнения %s", job_id)
        job = JobStatus(
            job_id=job_id,
            status=ComparisonStatus.failed,
            error=JobFailure(code="invalid_ml_response", message="Некорректный ответ сервиса анализа."),
        )

    if job is None or job.status == ComparisonStatus.queued:
        return comparison if submit else _read_comparison(session, job_id)
    with session.begin():
        row = _require_comparison(session, job_id, for_update=True)
        if not _is_current_attempt(row, attempt) or row.status == job.status:
            return _to_comparison(session, row)
        row.status = job.status
        if isinstance(job, JobResult):
            _save_result(session, row, job)
        elif job.error:
            row.error = job.error.model_dump()
        comparison_repo.update_comparison(session, row)
        return _to_comparison(session, row)


def _is_current_attempt(row: ComparisonRow, attempt: int) -> bool:
    return row.status in _PENDING and row.ml_attempt == attempt


def _submit_job(ml: Client, comparison: Comparison) -> JobStatus:
    payload = JobIn(
        job_id=comparison.comparison_id,
        reference_frame_id=comparison.reference_frame_id,
        candidate_frame_id=comparison.candidate_frame_id,
    )
    return ml_client.submit_job(ml, payload)


def _retry_job(session: Session, ml: Client, comparison: Comparison, attempt: int) -> JobStatus | None:
    job_id = comparison.comparison_id
    # Пока POST в пути, другой опрос ещё может получить 404 по тому же UUID.
    with _retry_lock:
        if job_id in _retrying:
            return None
        _retrying.add(job_id)
    try:
        with session.begin():
            row = _require_comparison(session, job_id, for_update=True)
            if not _is_current_attempt(row, attempt - 1):
                return None
            row.ml_attempt = attempt
            row.status = ComparisonStatus.queued
            comparison_repo.update_comparison(session, row)
        return _submit_job(ml, comparison)
    finally:
        with _retry_lock:
            _retrying.remove(job_id)


def _save_result(session: Session, row: ComparisonRow, result: JobResult) -> None:
    row.algo_version = result.algo_version
    row.alignment = result.alignment.model_dump(mode="json")
    row.coordinate_space = result.coordinate_space.model_dump(mode="json")
    row.artifacts = result.artifacts or None
    findings = [
        FindingRow(
            id=uuid4(),
            comparison_id=row.id,
            position=position,
            review_status=ReviewStatus.pending,
            **finding.model_dump(mode="json"),
        )
        for position, finding in enumerate(result.findings)
    ]
    comparison_repo.insert_findings(session, findings)


def get_artifact(session: Session, settings: Settings, comparison_id: UUID, kind: ArtifactKind) -> Path:
    with session.begin():
        row = _require_comparison(session, comparison_id)
        if row.status != ComparisonStatus.done or kind not in (row.artifacts or []):
            raise NotFound("Превью недоступно.")
    return storage.artifact_path(settings.artifacts_dir, comparison_id, kind)


def get_report(session: Session, comparison_id: UUID) -> ComparisonReport:
    comparison = _read_comparison(session, comparison_id)
    if comparison.status not in _WITH_RESULT:
        raise ReportNotReady("Отчёт для этого сравнения недоступен.")
    counts = Counter(finding.review_status for finding in comparison.findings)
    return ComparisonReport(
        generated_at=datetime.now(UTC),
        comparison=comparison,
        summary=ReportSummary(**{status: counts[status] for status in ReviewStatus}),
    )


def _read_comparison(session: Session, comparison_id: UUID) -> Comparison:
    with session.begin():
        return _to_comparison(session, _require_comparison(session, comparison_id))


def _require_comparison(session: Session, comparison_id: UUID, *, for_update: bool = False) -> ComparisonRow:
    row = comparison_repo.get_comparison(session, comparison_id, for_update=for_update)
    if row is None:
        raise NotFound("Сравнение не найдено.")
    return row


def _validate_result(job: JobStatus, result: JobResult) -> None:
    if result.job_id != job.job_id or result.status != job.status:
        raise ValueError("Результат не соответствует заданию ML.")
    if result.status == ComparisonStatus.done:
        if result.alignment.status != AlignmentStatus.ok:
            raise ValueError("Для готового сравнения необходимо успешное выравнивание.")
        if len(result.artifacts) != len(ArtifactKind) or set(result.artifacts) != set(ArtifactKind):
            raise ValueError("Для готового сравнения нужны все три превью.")
    elif (
        result.alignment.status != AlignmentStatus.needs_manual_alignment
        or result.artifacts
        or result.findings
    ):
        raise ValueError("При ручном выравнивании ожидается только диагностика.")


def _to_comparison(session: Session, row: ComparisonRow) -> Comparison:
    findings = []
    artifacts = None
    if row.status == ComparisonStatus.done:
        findings = comparison_repo.list_findings(session, row.id)
        base_url = f"/api/comparisons/{row.id}/artifacts"
        artifacts = ArtifactLinks(**{kind: f"{base_url}/{kind}" for kind in ArtifactKind})
    return Comparison(
        comparison_id=row.id,
        reference_frame_id=row.reference_frame_id,
        candidate_frame_id=row.candidate_frame_id,
        status=row.status,
        algo_version=row.algo_version,
        alignment=row.alignment,
        coordinate_space=row.coordinate_space,
        findings=[Finding.model_validate(finding, from_attributes=True) for finding in findings],
        artifacts=artifacts,
        error=row.error,
    )
