"""Внутренние типы данных CV."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..schemas import Alignment, ArtifactKind, CoordinateSpace, RawFinding

Image = NDArray[np.uint8]
DifferenceMap = NDArray[np.float32]


@dataclass(frozen=True)
class AlignmentResult:
    alignment: Alignment
    candidate: Image | None
    valid_mask: Image | None


@dataclass(frozen=True)
class PipelineResult:
    status: Literal["done", "needs_manual_alignment"]
    algo_version: str
    alignment: Alignment
    coordinate_space: CoordinateSpace
    findings: list[RawFinding]
    images: dict[ArtifactKind, Image]
