"""Чтение и запись строк пользовательского ревью."""

from uuid import UUID

from sqlalchemy.orm import Session

from ..db.models import FindingRow


def get_finding_for_update(session: Session, finding_id: UUID) -> FindingRow | None:
    """Читает замечание с блокировкой для изменения.

    Args:
        session: Открытая SQLAlchemy-сессия.
        finding_id: UUID замечания.
    Returns:
        Строка или None.
    Calls:
        session.scalar с select for update.
    """
    # TODO
    raise NotImplementedError


def update_finding(session: Session, finding: FindingRow) -> FindingRow:
    """Записывает изменённую строку замечания.

    Args:
        session: Открытая SQLAlchemy-сессия.
        finding: Загруженная строка с изменениями.
    Returns:
        Изменённая строка.
    Calls:
        session.flush.
    """
    # TODO
    raise NotImplementedError
