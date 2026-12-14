"""HTTP-ручки создания сцен и загрузки кадров."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, UploadFile

from ..schemas import Count, Frame, Scene, SceneIn
from .errors import unimplemented

router = APIRouter(prefix="/api/scenes")


@router.get("", operation_id="list_scenes")


def list_scenes() -> list[Scene]:
    """Возвращает список сцен.

    Returns:
        Список сцен.
    Calls:
        scene_service.list_scenes.
    """
    # TODO
    unimplemented()


@router.post("", status_code=201, operation_id="create_scene")
def create_scene(payload: SceneIn) -> Scene:
    """Создаёт сцену.

    Args:
        payload: Заголовок и описание новой сцены.
    Returns:
        Созданная сцена.
    Calls:
        scene_service.create_scene.
    """
    # TODO
    unimplemented()


@router.post("/{scene_id}/takes", status_code=201, operation_id="upload_take")
def upload_take(
    scene_id: UUID,
    file: Annotated[UploadFile, File()],
    timecode_ms: Annotated[Count | None, Form()] = None,
) -> Frame:
    """Загружает один кадр в новый дубль.

    Args:
        scene_id: UUID сцены.
        file: Multipart-файл кадра.
        timecode_ms: Время кадра от начала дубля в миллисекундах.
    Returns:
        Метаданные сохранённого кадра и идентификатор дубля.
    Calls:
        scene_service.upload_take с file.file и метаданными.
    """
    # TODO
    unimplemented()
