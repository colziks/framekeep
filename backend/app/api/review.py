"""HTTP-ручка ревью замечаний."""

from uuid import UUID

from fastapi import APIRouter

from ..schemas import Finding, ReviewIn
from ..services import review_service
from .dependencies import SessionDep

router = APIRouter(prefix="/api/findings")


@router.patch("/{finding_id}/review", operation_id="review_finding")
def review_finding(finding_id: UUID, payload: ReviewIn, session: SessionDep) -> Finding:
    return review_service.review_finding(session, finding_id, payload)
