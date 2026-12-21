"""Таблицы PostgreSQL, принадлежащие Backend."""

from typing import Any
from uuid import UUID

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class SceneRow(Base):
    __tablename__ = "scene"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str]


class TakeRow(Base):
    __tablename__ = "take"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    scene_id: Mapped[UUID] = mapped_column(ForeignKey("scene.id"), index=True)


class FrameRow(Base):
    __tablename__ = "frame"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    take_id: Mapped[UUID] = mapped_column(ForeignKey("take.id"), index=True)
    width: Mapped[int]
    height: Mapped[int]
    timecode_ms: Mapped[int | None] = mapped_column(BigInteger)


class ComparisonRow(Base):
    __tablename__ = "comparison"
    __table_args__ = (
        CheckConstraint("reference_frame_id <> candidate_frame_id", name="comparison_distinct_frames"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    reference_frame_id: Mapped[UUID] = mapped_column(ForeignKey("frame.id"))
    candidate_frame_id: Mapped[UUID] = mapped_column(ForeignKey("frame.id"))
    status: Mapped[str] = mapped_column(String(32))
    ml_attempt: Mapped[int] = mapped_column(server_default="1")
    algo_version: Mapped[str | None]
    alignment: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    coordinate_space: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    artifacts: Mapped[list[str] | None] = mapped_column(JSONB(none_as_null=True))
    error: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))


class FindingRow(Base):
    __tablename__ = "finding"
    __table_args__ = (UniqueConstraint("comparison_id", "position"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    comparison_id: Mapped[UUID] = mapped_column(ForeignKey("comparison.id"))
    position: Mapped[int]
    type: Mapped[str]
    bbox_xywh: Mapped[list[int]] = mapped_column(JSONB)
    score: Mapped[float]
    source: Mapped[str]
    review_status: Mapped[str]
    comment: Mapped[str | None] = mapped_column(String(2000))
