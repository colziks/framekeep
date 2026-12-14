"""Геометрическая регистрация кандидата в пространстве эталона."""

from .types import AlignmentResult, Image


def align(reference: Image, candidate: Image, seed: int) -> AlignmentResult:
    """Пробует выровнять кадр B относительно A и оценивает качество.

    Args:
        reference: Рабочий BGR-кадр A.
        candidate: Рабочий BGR-кадр B.
        seed: Начальное состояние для воспроизводимой регистрации.
    Returns:
        Диагностика, выровненный кадр и маска допустимой области при успехе.
    Calls:
        OpenCV ORB, RANSAC и ECC, затем проверка метрик выравнивания.
    """
    # TODO
    raise NotImplementedError
