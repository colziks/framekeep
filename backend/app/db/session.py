"""Фабрика сессий SQLAlchemy для сервисного слоя."""

from sqlalchemy.orm import Session, sessionmaker

from ..config import Settings


def make_session_factory(settings: Settings) -> sessionmaker[Session]:
    """Готовит фабрику короткоживущих сессий PostgreSQL.

    Args:
        settings: Настройки подключения к БД.
    Returns:
        Фабрика новых синхронных сессий.
    Calls:
        sqlalchemy.create_engine и sqlalchemy.orm.sessionmaker.
    """
    # TODO
    raise NotImplementedError
