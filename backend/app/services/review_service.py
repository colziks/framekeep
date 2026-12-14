"""Правила пользовательского ревью."""

from uuid import UUID

from sqlalchemy.orm import Session

from ..schemas import Finding, ReviewIn


def review_finding(session: Session, finding_id: UUID, payload: ReviewIn) -> Finding:
    """Обновляет решение и комментарий в транзакции.

    Args:
        session: SQLAlchemy-сессия запроса.
        finding_id: UUID замечания.
        payload: Статус и комментарий либо None для очистки.
    Returns:
        DTO обновлённого замечания.
    Calls:
        review_repo.get_finding_for_update, review_repo.update_finding и session.commit.
    """
    # TODO
    raise NotImplementedError
