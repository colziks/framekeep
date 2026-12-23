"""HTTP-ручки создания сцен и загрузки кадров."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends

from ..schemas import Frame, Scene, SceneIn
from ..services import scene_service
from .dependencies import SessionDep, SettingsDep
from .upload import TakeUpload, read_upload

router = APIRouter(prefix="/api/scenes")


@router.get("", operation_id="list_scenes")
def list_scenes(session: SessionDep) -> list[Scene]:
    return scene_service.list_scenes(session)


@router.post("", status_code=201, operation_id="create_scene")
def create_scene(payload: SceneIn, session: SessionDep) -> Scene:
    return scene_service.create_scene(session, payload)


@router.post("/{scene_id}/takes", status_code=201, operation_id="upload_take")
def upload_take(
    scene_id: UUID,
    session: SessionDep,
    settings: SettingsDep,
    upload: Annotated[TakeUpload, Depends(read_upload)],
) -> Frame:
    return scene_service.upload_take(session, settings, scene_id, upload.file.file, upload.timecode_ms)
