"""Чтение и запись строк сравнений и замечаний."""

from uuid import UUID

from sqlalchemy.orm import Session

from ..db.models import ComparisonRow, FindingRow


def insert_comparison(session: Session, comparison: ComparisonRow) -> ComparisonRow:
    """Добавляет строку сравнения в транзакцию.

    Args:
        session: Открытая SQLAlchemy-сессия.
        comparison: Новая строка сравнения.
    Returns:
        Добавленная строка.
    Calls:
        session.add и session.flush.
    """
    # TODO
    raise NotImplementedError


def get_comparison(session: Session, comparison_id: UUID, *, for_update: bool = False) -> ComparisonRow | None:
    """Читает строку сравнения с опциональной блокировкой.

    Args:
        session: Открытая SQLAlchemy-сессия.
        comparison_id: UUID сравнения.
        for_update: Запросить блокировку строки в текущей транзакции.
    Returns:
        Строка или None.
    Calls:
        session.scalar с select и опциональным with_for_update.
    """
    # TODO
    raise NotImplementedError


def update_comparison(session: Session, comparison: ComparisonRow) -> ComparisonRow:
    """Фиксирует изменённые поля строки в текущей транзакции.

    Args:
        session: Открытая SQLAlchemy-сессия.
        comparison: Загруженная строка с изменениями.
    Returns:
        Обновлённая строка.
    Calls:
        session.flush.
    """
    # TODO
    raise NotImplementedError


def insert_findings(session: Session, findings: list[FindingRow]) -> list[FindingRow]:
    """Записывает строки замечаний одним набором.

    Args:
        session: Открытая SQLAlchemy-сессия.
        findings: Подготовленные строки замечаний с заданным порядком.
    Returns:
        Сохранённые в транзакции строки.
    Calls:
        session.add_all и session.flush.
    """
    # TODO
    raise NotImplementedError


def list_findings(session: Session, comparison_id: UUID) -> list[FindingRow]:
    """Читает замечания сравнения по position.

    Args:
        session: Открытая SQLAlchemy-сессия.
        comparison_id: UUID сравнения.
    Returns:
        Список замечаний в порядке модели.
    Calls:
        session.scalars с фильтром и сортировкой.
    """
    # TODO
    raise NotImplementedError
