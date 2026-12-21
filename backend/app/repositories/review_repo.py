"""Чтение и запись строк пользовательского ревью."""

from uuid import UUID

from sqlalchemy.orm import Session

from ..db.models import FindingRow


def get_finding_for_update(session: Session, finding_id: UUID) -> FindingRow | None:
    return session.get(FindingRow, finding_id, with_for_update=True, populate_existing=True)


def update_finding(session: Session, finding: FindingRow) -> FindingRow:
    session.flush()
    return finding
