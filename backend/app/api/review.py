"""HTTP-ручка ревью замечаний."""

from uuid import UUID

from fastapi import APIRouter

from ..schemas import Finding, ReviewIn
from .errors import unimplemented

router = APIRouter(prefix="/api/findings")


@router.patch("/{finding_id}/review", operation_id="review_finding")


def review_finding(finding_id: UUID, payload: ReviewIn) -> Finding:
    """Обновляет результат пользовательского ревью.

    Args:
        finding_id: UUID замечания.
        payload: Новый статус и комментарий.
    Returns:
        Замечание после ревью.
    Calls:
        review_service.review_finding.
    """
    # TODO
    unimplemented()
