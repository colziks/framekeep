"""Сценарии создания сцен и загрузки кадров."""

from typing import BinaryIO
from uuid import UUID

from sqlalchemy.orm import Session

from ..config import Settings
from ..schemas import Frame, Scene, SceneIn


def list_scenes(session: Session) -> list[Scene]:
    """Возвращает сцены для интерфейса.

    Args:
        session: SQLAlchemy-сессия запроса.
    Returns:
        Список публичных DTO сцен.
    Calls:
        scene_repo.list_scenes и преобразование строк в Scene.
    """
    # TODO
    raise NotImplementedError


def create_scene(session: Session, payload: SceneIn) -> Scene:
    """Назначает UUID и сохраняет новую сцену.

    Args:
        session: SQLAlchemy-сессия запроса.
        payload: Заголовок и описание сцены.
    Returns:
        Публичный DTO созданной сцены.
    Calls:
        uuid4, scene_repo.insert_scene и session.commit.
    """
    # TODO
    raise NotImplementedError


def upload_take(
    session: Session, settings: Settings, scene_id: UUID, stream: BinaryIO, timecode_ms: int | None,
) -> Frame:
    """Создаёт дубль с одним загруженным кадром.

    Args:
        session: SQLAlchemy-сессия запроса.
        settings: Каталог исходников и лимит размера.
        scene_id: UUID существующей сцены.
        stream: Бинарное содержимое файла.
        timecode_ms: Время от начала дубля в миллисекундах.
    Returns:
        Метаданные сохранённого кадра и идентификатор дубля.
    Calls:
        scene_repo.get_scene, storage.save_frame и scene_repo.insert_take_and_frame.
        При ошибке записи выполняет rollback и storage.remove_frame.
    """
    # TODO
    raise NotImplementedError
