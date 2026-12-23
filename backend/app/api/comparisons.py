"""HTTP-ручки сравнения, рабочих изображений и отчёта."""

from uuid import UUID

from fastapi import APIRouter
from fastapi.responses import FileResponse

from ..schemas import ArtifactKind, Comparison, ComparisonIn, ComparisonReport
from ..services import comparison_service
from .dependencies import MLClientDep, SessionDep, SettingsDep

router = APIRouter(prefix="/api/comparisons")


@router.post("", status_code=202, operation_id="create_comparison")
def create_comparison(payload: ComparisonIn, session: SessionDep, ml: MLClientDep) -> Comparison:
    return comparison_service.create_comparison(session, payload, ml)


@router.get("/{comparison_id}", operation_id="get_comparison")
def get_comparison(comparison_id: UUID, session: SessionDep, ml: MLClientDep) -> Comparison:
    return comparison_service.get_comparison(session, comparison_id, ml)


@router.get(
    "/{comparison_id}/artifacts/{kind}",
    response_class=FileResponse,
    operation_id="get_comparison_artifact",
)
def get_comparison_artifact(
    comparison_id: UUID,
    kind: ArtifactKind,
    session: SessionDep,
    settings: SettingsDep,
) -> FileResponse:
    path = comparison_service.get_artifact(session, settings, comparison_id, kind)
    return FileResponse(path, media_type="image/png")


@router.get("/{comparison_id}/report", operation_id="get_comparison_report")
def get_comparison_report(comparison_id: UUID, session: SessionDep) -> ComparisonReport:
    return comparison_service.get_report(session, comparison_id)
