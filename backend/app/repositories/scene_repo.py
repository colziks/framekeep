"""Чтение и запись сцен, дублей и кадров."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import FrameRow, SceneRow, TakeRow


def list_scenes(session: Session) -> list[SceneRow]:
    return list(session.scalars(select(SceneRow).order_by(SceneRow.title, SceneRow.id)))


def get_scene(session: Session, scene_id: UUID, *, for_update: bool = False) -> SceneRow | None:
    return session.get(SceneRow, scene_id, with_for_update=for_update)


def insert_scene(session: Session, scene: SceneRow) -> SceneRow:
    session.add(scene)
    session.flush()
    return scene


def insert_take_and_frame(session: Session, take: TakeRow, frame: FrameRow) -> FrameRow:
    # Между моделями нет ORM relationship, поэтому сначала записываем родительский дубль.
    session.add(take)
    session.flush()
    session.add(frame)
    session.flush()
    return frame


def get_frame_scene_id(session: Session, frame_id: UUID) -> UUID | None:
    return session.scalar(select(TakeRow.scene_id).join(FrameRow).where(FrameRow.id == frame_id))
