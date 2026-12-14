"""Чтение и запись сцен, дублей и кадров."""

from uuid import UUID

from sqlalchemy.orm import Session

from ..db.models import FrameRow, SceneRow, TakeRow


def list_scenes(session: Session) -> list[SceneRow]:
    """Читает сцены.

    Args:
        session: Открытая SQLAlchemy-сессия.
    Returns:
        Строки сцен в стабильном порядке.
    Calls:
        session.scalars с select по SceneRow.
    """
    # TODO
    raise NotImplementedError


def get_scene(session: Session, scene_id: UUID) -> SceneRow | None:
    """Читает сцену по ключу.

    Args:
        session: Открытая SQLAlchemy-сессия.
        scene_id: UUID сцены.
    Returns:
        Строка или None.
    Calls:
        session.get для SceneRow.
    """
    # TODO
    raise NotImplementedError


def insert_scene(session: Session, scene: SceneRow) -> SceneRow:
    """Добавляет сцену в текущую транзакцию.

    Args:
        session: Открытая SQLAlchemy-сессия.
        scene: Новая строка сцены.
    Returns:
        Добавленная строка.
    Calls:
        session.add и session.flush.
    """
    # TODO
    raise NotImplementedError


def insert_take_and_frame(session: Session, take: TakeRow, frame: FrameRow) -> FrameRow:
    """Добавляет связанные строки дубля и кадра.

    Args:
        session: Открытая SQLAlchemy-сессия.
        take: Новая строка дубля.
        frame: Новый кадр с take_id из take.
    Returns:
        Добавленная строка кадра.
    Calls:
        session.add_all и session.flush.
    """
    # TODO
    raise NotImplementedError


def get_frame_scene_id(session: Session, frame_id: UUID) -> UUID | None:
    """Читает UUID сцены кадра через его дубль.

    Args:
        session: Открытая SQLAlchemy-сессия.
        frame_id: UUID кадра.
    Returns:
        UUID сцены или None для неизвестного кадра.
    Calls:
        session.scalar с join по FrameRow и TakeRow.
    """
    # TODO
    raise NotImplementedError
