"""Карта различий и выделение регионов."""

from ..schemas import RawFinding
from .types import DifferenceMap, Image


def compute_difference(reference: Image, candidate: Image, valid_mask: Image) -> DifferenceMap:
    """Вычисляет интенсивность изменений в общей рабочей области.

    Args:
        reference: Рабочий BGR-кадр A.
        candidate: B, выровненный в пространство A.
        valid_mask: Маска пикселей с валидными данными обоих кадров.
    Returns:
        Карта float32 со значениями от 0 до 1.
    Calls:
        skimage.metrics.structural_similarity и OpenCV для применения маски.
    """
    # TODO
    raise NotImplementedError


def extract_regions(difference: DifferenceMap, valid_mask: Image) -> list[RawFinding]:
    """Находит прямоугольные регионы потенциальных отличий.

    Args:
        difference: Карта интенсивности отличий.
        valid_mask: Маска общей рабочей области.
    Returns:
        Список областей с bbox и оценкой в пространстве A.
    Calls:
        OpenCV для морфологии и компонент связности.
    """
    # TODO
    raise NotImplementedError
