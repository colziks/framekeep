"""DTO публичного API. Источник HTTP-контракта — backend/backend.yaml."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

Count = Annotated[int, Field(ge=0)]
TimecodeMs = Annotated[int, Field(ge=0, le=2**63 - 1)]
Dimension = Annotated[int, Field(gt=0)]
Ratio = Annotated[float, Field(ge=0, le=1)]
# PostgreSQL запрещает нулевой символ в текстовых полях.
Text = Annotated[str, Field(pattern=r"^[^\u0000]*$")]
Comment = Annotated[Text, Field(max_length=2000)]
BoundingBox = tuple[Count, Count, Dimension, Dimension]


class ModelMode(StrEnum):
    classical = "classical"
    detector = "detector"


class ReviewStatus(StrEnum):
    pending = "pending"
    accepted = "accepted"
    rejected = "rejected"


class AlignmentStatus(StrEnum):
    ok = "ok"
    needs_manual_alignment = "needs_manual_alignment"


class ComparisonStatus(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    needs_manual_alignment = "needs_manual_alignment"
    failed = "failed"


class ArtifactKind(StrEnum):
    reference = "reference"
    candidate = "candidate"
    difference = "difference"


class FindingType(StrEnum):
    visual_change = "visual_change"
    moved = "moved"
    missing = "missing"
    color = "color"
    liquid_level = "liquid_level"


class FindingSource(StrEnum):
    ssim = "ssim"
    absdiff = "absdiff"
    detector = "detector"
    color_hist = "color_hist"


class Health(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    status: Literal["ok"] = "ok"
    model_mode: ModelMode


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail


class JobFailure(ErrorDetail):
    pass


class CoordinateSpace(BaseModel):
    width: Dimension
    height: Dimension
    scale_to_original: float = Field(gt=0)


class Alignment(BaseModel):
    method: str
    status: AlignmentStatus
    inliers: Count
    inlier_ratio: Ratio
    coverage: Ratio


class ArtifactLinks(BaseModel):
    reference: str
    candidate: str
    difference: str


class Finding(BaseModel):
    id: UUID
    type: FindingType
    bbox_xywh: BoundingBox
    score: Ratio
    source: FindingSource
    review_status: ReviewStatus
    comment: Comment | None


class Comparison(BaseModel):
    comparison_id: UUID
    reference_frame_id: UUID
    candidate_frame_id: UUID
    algo_version: str | None
    status: ComparisonStatus
    alignment: Alignment | None
    coordinate_space: CoordinateSpace | None
    findings: list[Finding]
    artifacts: ArtifactLinks | None
    error: JobFailure | None


class SceneIn(BaseModel):
    title: Text = Field(min_length=1, max_length=200)
    description: Text = ""


class Scene(SceneIn):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    id: UUID


class Frame(BaseModel):
    id: UUID
    take_id: UUID
    width: Dimension
    height: Dimension
    timecode_ms: TimecodeMs | None


class ComparisonIn(BaseModel):
    reference_frame_id: UUID
    candidate_frame_id: UUID


class ReviewIn(BaseModel):
    status: ReviewStatus
    comment: Comment | None = None


class ReportSummary(BaseModel):
    pending: Count
    accepted: Count
    rejected: Count


class ComparisonReport(BaseModel):
    generated_at: datetime
    comparison: Comparison
    summary: ReportSummary
