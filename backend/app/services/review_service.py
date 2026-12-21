"""Правила пользовательского ревью."""

from uuid import UUID

from sqlalchemy.orm import Session

from ..errors import NotFound
from ..repositories import review_repo
from ..schemas import Finding, ReviewIn


def review_finding(session: Session, finding_id: UUID, payload: ReviewIn) -> Finding:
    with session.begin():
        finding = review_repo.get_finding_for_update(session, finding_id)
        if finding is None:
            raise NotFound("Замечание не найдено.")
        finding.review_status = payload.status
        finding.comment = payload.comment
        review_repo.update_finding(session, finding)
        return Finding.model_validate(finding, from_attributes=True)
