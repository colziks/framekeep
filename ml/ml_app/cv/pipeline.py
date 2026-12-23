"""Единая точка входа для анализа двух кадров в памяти."""

import cv2
import numpy as np

from ..schemas import ArtifactKind, CoordinateSpace, ModelMode
from . import align, detector, diff, rank
from .types import Image, PipelineResult

ALGO_VERSION = "classical-v1"
MAX_FINDINGS = 50


def resize_frame(image: Image, width: int) -> Image:
    """Масштабирует изображение с сохранением пропорций."""
    if width <= 0 or image.size == 0:
        raise ValueError("Invalid image size")

    original_height, original_width = image.shape[:2]

    height = max(
        1,
        round(original_height * width / original_width),
    )

    interpolation = (
        cv2.INTER_AREA
        if width < original_width
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        image,
        (width, height),
        interpolation=interpolation,
    )


def compare(
    reference: Image,
    candidate: Image,
    work_width: int,
    mode: ModelMode,
    seed: int,
) -> PipelineResult:
    """Сравнивает кадры в координатах рабочего эталона."""

    # 1. Масштабирование исходных кадров.
    reference_work = resize_frame(reference, work_width)
    candidate_work = resize_frame(candidate, work_width)

    height, width = reference_work.shape[:2]

    coordinate_space = CoordinateSpace(
        width=width,
        height=height,
        scale_to_original=reference.shape[1] / width,
    )

    algo_version = (
        ALGO_VERSION if mode == "classical" else "detector-v1"
    )

    # 2. Геометрическое выравнивание кадров.
    aligned = align.align(
        reference_work,
        candidate_work,
        seed,
    )

    # 3. Обработка неудачного выравнивания.
    if aligned.alignment.status == "needs_manual_alignment":
        return PipelineResult(
            status="needs_manual_alignment",
            algo_version=algo_version,
            alignment=aligned.alignment,
            coordinate_space=coordinate_space,
            findings=[],
            images={},
        )

    if aligned.candidate is None or aligned.valid_mask is None:
        raise ValueError("Alignment did not return image or mask")

    if aligned.candidate.shape != reference_work.shape:
        raise ValueError("Aligned image has invalid dimensions")

    if aligned.valid_mask.shape != (height, width):
        raise ValueError("Invalid alignment mask dimensions")

    # 4. Вычисление карты различий.
    difference = diff.compute_difference(
        reference_work,
        aligned.candidate,
        aligned.valid_mask,
    )

    if difference.shape != (height, width):
        raise ValueError("Invalid difference map dimensions")

    if not np.isfinite(difference).all():
        raise ValueError("Difference map contains invalid values")

    difference = np.clip(difference, 0.0, 1.0)

    difference = np.where(
        aligned.valid_mask > 0,
        difference,
        0.0,
    ).astype(np.float32)

    # 5. Выделение областей потенциальных изменений.
    findings = diff.extract_regions(
        difference,
        aligned.valid_mask,
    )

    # 6. Дополнительный анализ в режиме detector.
    if mode == "detector":
        findings = findings + detector.detect_changes(
            reference_work,
            aligned.candidate,
        )

    # 7. Ранжирование найденных замечаний.
    findings = rank.rank_findings(
        findings,
        limit=MAX_FINDINGS,
    )

    # 8. Преобразование карты различий в рабочий PNG.
    difference_png = np.rint(
        difference * 255
    ).astype(np.uint8)

    images = {
        ArtifactKind.reference: reference_work,
        ArtifactKind.candidate: aligned.candidate,
        ArtifactKind.difference: difference_png,
    }

    # 9. Формирование итогового результата.
    return PipelineResult(
        status="done",
        algo_version=algo_version,
        alignment=aligned.alignment,
        coordinate_space=coordinate_space,
        findings=findings,
        images=images,
    )
