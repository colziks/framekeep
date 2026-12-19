"""Создание сравнений, сохранение результатов и выдача отчётов."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from ..config import Settings
from ..db.models import ComparisonRow, FindingRow
from ..errors import InvalidRequest, NotFound, ReportNotReady
from ..integrations import storage
from ..integrations.ml_client import JobResult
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
    ReportSummary,
    ReviewStatus,
)


def create_comparison(session: Session, payload: ComparisonIn) -> Comparison:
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
        return _to_comparison(session, row)


def get_comparison(session: Session, comparison_id: UUID) -> Comparison:
    return _to_comparison(session, _require_comparison(session, comparison_id))


def save_result(session: Session, comparison_id: UUID, result: JobResult) -> Comparison:
    """Сохраняет результат один раз, даже если его одновременно получили несколько клиентов."""
    if result.job_id != comparison_id:
        raise InvalidRequest("Результат относится к другому сравнению.")
    with session.begin():
        row = _require_comparison(session, comparison_id, for_update=True)
        if row.status not in (ComparisonStatus.queued, ComparisonStatus.running):
            return _to_comparison(session, row)

        _validate_result(result)
        row.status = result.status
        row.algo_version = result.algo_version
        row.alignment = result.alignment.model_dump(mode="json")
        row.coordinate_space = result.coordinate_space.model_dump(mode="json")
        row.artifacts = result.artifacts or None
        comparison_repo.update_comparison(session, row)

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
        return _to_comparison(session, row)


def get_artifact(session: Session, settings: Settings, comparison_id: UUID, kind: ArtifactKind) -> Path:
    with session.begin():
        row = _require_comparison(session, comparison_id)
        if row.status != ComparisonStatus.done or kind not in (row.artifacts or []):
            raise NotFound("Превью недоступно.")
    return storage.artifact_path(settings.artifacts_dir, comparison_id, kind)


def get_report(session: Session, comparison_id: UUID) -> ComparisonReport:
    comparison = get_comparison(session, comparison_id)
    if comparison.status not in (ComparisonStatus.done, ComparisonStatus.needs_manual_alignment):
        raise ReportNotReady("Отчёт для этого сравнения недоступен.")
    counts = Counter(finding.review_status for finding in comparison.findings)
    return ComparisonReport(
        generated_at=datetime.now(UTC),
        comparison=comparison,
        summary=ReportSummary(**{status: counts[status] for status in ReviewStatus}),
    )


def _require_comparison(session: Session, comparison_id: UUID, *, for_update: bool = False) -> ComparisonRow:
    row = comparison_repo.get_comparison(session, comparison_id, for_update=for_update)
    if row is None:
        raise NotFound("Сравнение не найдено.")
    return row


def _validate_result(result: JobResult) -> None:
    if result.status == ComparisonStatus.done:
        if result.alignment.status != AlignmentStatus.ok:
            raise InvalidRequest("Для готового сравнения необходимо успешное выравнивание.")
        if len(result.artifacts) != len(ArtifactKind) or set(result.artifacts) != set(ArtifactKind):
            raise InvalidRequest("Для готового сравнения нужны все три превью.")
    elif (
        result.alignment.status != AlignmentStatus.needs_manual_alignment
        or result.artifacts
        or result.findings
    ):
        raise InvalidRequest("При ручном выравнивании ожидается только диагностика.")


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
