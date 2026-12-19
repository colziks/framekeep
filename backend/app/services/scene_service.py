"""Сценарии создания сцен и загрузки кадров."""

from contextlib import ExitStack
from typing import BinaryIO
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from ..config import Settings
from ..db.models import FrameRow, SceneRow, TakeRow
from ..errors import NotFound
from ..integrations import storage
from ..repositories import scene_repo
from ..schemas import Frame, Scene, SceneIn


def list_scenes(session: Session) -> list[Scene]:
    return [Scene.model_validate(row, from_attributes=True) for row in scene_repo.list_scenes(session)]


def create_scene(session: Session, payload: SceneIn) -> Scene:
    with session.begin():
        scene = scene_repo.insert_scene(session, SceneRow(id=uuid4(), **payload.model_dump()))
        return Scene.model_validate(scene, from_attributes=True)


def upload_take(
    session: Session, settings: Settings, scene_id: UUID, stream: BinaryIO, timecode_ms: int | None,
) -> Frame:
    """Сохраняет кадр и новый дубль, удаляя исходник при любой ошибке вплоть до commit."""
    frame_id = uuid4()
    with ExitStack() as cleanup:
        with session.begin():
            if scene_repo.get_scene(session, scene_id) is None:
                raise NotFound("Сцена не найдена.")

            stored = storage.save_frame(settings.uploads_dir, frame_id, stream, settings.max_upload_bytes)
            cleanup.callback(storage.remove_frame, settings.uploads_dir, frame_id)
            take = TakeRow(id=uuid4(), scene_id=scene_id)
            frame = FrameRow(
                id=frame_id, take_id=take.id, width=stored.width, height=stored.height, timecode_ms=timecode_ms,
            )
            scene_repo.insert_take_and_frame(session, take, frame)
            result = Frame.model_validate(frame, from_attributes=True)
        cleanup.pop_all()
    return result
