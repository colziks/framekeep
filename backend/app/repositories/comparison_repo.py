"""Чтение и запись строк сравнений и замечаний."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import ComparisonRow, FindingRow


def insert_comparison(session: Session, comparison: ComparisonRow) -> ComparisonRow:
    session.add(comparison)
    session.flush()
    return comparison


def get_comparison(
    session: Session,
    comparison_id: UUID,
    *,
    for_update: bool = False,
) -> ComparisonRow | None:
    return session.get(ComparisonRow, comparison_id, with_for_update=for_update, populate_existing=for_update)


def update_comparison(session: Session, comparison: ComparisonRow) -> ComparisonRow:
    session.flush()
    return comparison


def insert_findings(session: Session, findings: list[FindingRow]) -> list[FindingRow]:
    session.add_all(findings)
    session.flush()
    return findings


def list_findings(session: Session, comparison_id: UUID) -> list[FindingRow]:
    query = select(FindingRow).where(FindingRow.comparison_id == comparison_id).order_by(FindingRow.position)
    return list(session.scalars(query))
