"""DTO внутреннего ML API. Источник HTTP-контракта — ml/ml.yaml."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

Count = Annotated[int, Field(ge=0)]
Dimension = Annotated[int, Field(gt=0)]
Ratio = Annotated[float, Field(ge=0, le=1)]
BoundingBox = tuple[Count, Count, Dimension, Dimension]
ModelMode = Literal["classical", "detector"]


class ArtifactKind(StrEnum):
    reference = "reference"
    candidate = "candidate"
    difference = "difference"


class JobState(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    needs_manual_alignment = "needs_manual_alignment"
    failed = "failed"


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    model_mode: ModelMode


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail


class JobFailure(ErrorDetail):
    pass


class JobIn(BaseModel):
    job_id: UUID
    reference_frame_id: UUID
    candidate_frame_id: UUID


class JobStatus(BaseModel):
    job_id: UUID
    status: JobState
    error: JobFailure | None


class Alignment(BaseModel):
    method: str
    status: Literal["ok", "needs_manual_alignment"]
    inliers: Count
    inlier_ratio: Ratio
    coverage: Ratio


class CoordinateSpace(BaseModel):
    width: Dimension
    height: Dimension
    scale_to_original: float = Field(gt=0)


class RawFinding(BaseModel):
    type: Literal["visual_change", "moved", "missing", "color", "liquid_level"]
    bbox_xywh: BoundingBox
    score: Ratio
    source: Literal["ssim", "absdiff", "detector", "color_hist"]


class JobResult(BaseModel):
    job_id: UUID
    status: Literal["done", "needs_manual_alignment"]
    algo_version: str
    alignment: Alignment
    coordinate_space: CoordinateSpace
    findings: list[RawFinding]
    artifacts: list[ArtifactKind]
