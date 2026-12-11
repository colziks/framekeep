"""ЧЕРНОВИК контракта из плана (разд. 12). Утверждают Ангелина и Максим до дня 2.

Контракты данных. Менять только через PR с одобрением tech lead и frontend lead.

bbox_xywh — [x, y, w, h] в пикселях РАБОЧЕГО кадра: эталон A, приведённый к ширине WORK_WIDTH
(по умолчанию 960). Масштаб к исходнику: coordinate_space.scale_to_original.
"""
from enum import Enum

from pydantic import BaseModel, Field


class ReviewStatus(str, Enum):
    pending = "pending"
    accepted = "accepted"
    rejected = "rejected"


class AlignmentStatus(str, Enum):
    ok = "ok"
    needs_manual_alignment = "needs_manual_alignment"


class CoordinateSpace(BaseModel):
    width: int
    height: int
    scale_to_original: float = 1.0


class Alignment(BaseModel):
    method: str = "ORB_RANSAC"
    status: AlignmentStatus
    inliers: int = 0
    inlier_ratio: float = 0.0
    coverage: float = 0.0


class Finding(BaseModel):
    id: str
    type: str = "visual_change"  # visual_change | moved | missing | color | liquid_level
    bbox_xywh: list[int] = Field(min_length=4, max_length=4)
    score: float
    source: str = "ssim"  # ssim | absdiff | detector | color_hist
    review_status: ReviewStatus = ReviewStatus.pending
    comment: str | None = None


class Comparison(BaseModel):
    comparison_id: str
    reference_frame_id: str
    candidate_frame_id: str
    algo_version: str
    status: str  # done | needs_manual_alignment | failed
    alignment: Alignment | None = None
    coordinate_space: CoordinateSpace | None = None
    findings: list[Finding] = []


class SceneIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = ""


class Scene(SceneIn):
    id: str


class Frame(BaseModel):
    id: str
    take_id: str
    width: int
    height: int
    timecode_ms: int | None = None


class ComparisonIn(BaseModel):
    reference_frame_id: str
    candidate_frame_id: str


class ReviewIn(BaseModel):
    status: ReviewStatus
    comment: str | None = Field(default=None, max_length=2000)
