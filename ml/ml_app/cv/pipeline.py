"""Единая точка входа для анализа двух кадров в памяти."""

from ..schemas import ModelMode
from .types import Image, PipelineResult


def compare(reference: Image, candidate: Image, work_width: int, mode: ModelMode, seed: int) -> PipelineResult:
    """Запускает обработку пары и собирает рабочие изображения и результат.

    Args:
        reference: Декодированный BGR-кадр A.
        candidate: Декодированный BGR-кадр B.
        work_width: Целевая ширина рабочего пространства A.
        mode: classical или detector.
        seed: Начальное состояние для воспроизводимости.
    Returns:
        Диагностика и координаты, а при успехе также findings и рабочие изображения.
    Calls:
        cv2.resize, align.align, diff.compute_difference, diff.extract_regions, rank.rank_findings,
        при mode=detector также detector.detect_changes.
    """
    # TODO
    raise NotImplementedError
