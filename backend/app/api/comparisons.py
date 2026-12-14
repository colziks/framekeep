"""HTTP-ручки сравнения, рабочих изображений и отчёта."""

from uuid import UUID

from fastapi import APIRouter
from fastapi.responses import FileResponse

from ..schemas import ArtifactKind, Comparison, ComparisonIn, ComparisonReport
from .errors import unimplemented

router = APIRouter(prefix="/api/comparisons")


@router.post("", status_code=202, operation_id="create_comparison")


def create_comparison(payload: ComparisonIn) -> Comparison:
    """Принимает запрос на сравнение.

    Args:
        payload: UUID эталонного и проверяемого кадров.
    Returns:
        Принятое сравнение.
    Calls:
        comparison_service.create_comparison.
    """
    # TODO
    unimplemented()


@router.get("/{comparison_id}", operation_id="get_comparison")
def get_comparison(comparison_id: UUID) -> Comparison:
    """Возвращает состояние сравнения и доступные findings.

    Args:
        comparison_id: UUID сравнения.
    Returns:
        Текущее состояние сравнения.
    Calls:
        comparison_service.get_comparison.
    """
    # TODO
    unimplemented()


@router.get("/{comparison_id}/artifacts/{kind}", response_class=FileResponse, operation_id="get_comparison_artifact")
def get_comparison_artifact(comparison_id: UUID, kind: ArtifactKind) -> FileResponse:
    """Выдаёт одно рабочее PNG-изображение.

    Args:
        comparison_id: UUID сравнения.
        kind: Вид рабочего изображения.
    Returns:
        Поток PNG-изображения.
    Calls:
        comparison_service.get_artifact и FileResponse.
    """
    # TODO
    unimplemented()


@router.get("/{comparison_id}/report", operation_id="get_comparison_report")
def get_comparison_report(comparison_id: UUID) -> ComparisonReport:
    """Формирует HTTP-ответ с JSON-отчётом.

    Args:
        comparison_id: UUID завершённого сравнения.
    Returns:
        Сравнение с актуальными итогами ревью.
    Calls:
        comparison_service.get_report.
    """
    # TODO
    unimplemented()
