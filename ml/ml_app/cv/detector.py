"""Опциональное уточнение CV-результата детектором."""

from ..schemas import RawFinding
from .types import Image


def detect_changes(reference: Image, candidate: Image) -> list[RawFinding]:
    """Сравнивает объекты на выровненной паре в режиме detector.

    Args:
        reference: Рабочий кадр A.
        candidate: Выровненный кадр B.
    Returns:
        Дополнительные области изменений с оценкой и источником.
    Calls:
        Выбранный детектор и сопоставление его результатов между A и B.
    """
    # TODO
    raise NotImplementedError
