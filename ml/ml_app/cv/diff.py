"""Карта различий и выделение регионов."""
import cv2
import numpy as np
from skimage.metrics import structural_similarity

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
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    candidate_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    _, similarity = structural_similarity(reference_gray,candidate_gray,data_range=255,full=True,win_size=7)
    difference = np.clip(1.0 - similarity, 0.0, 1.0)
    difference = difference.astype(np.float32)
    mask = (valid_mask > 0).astype(np.uint8)
    kernel = np.ones((7, 7), dtype=np.uint8)
    mask = cv2.erode(mask, kernel)
    difference = cv2.bitwise_and(difference, difference, mask=mask)
    return difference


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
    threshold = 0.25
    min_area = 50

    mask = (valid_mask > 0).astype(np.uint8)
    binary = (difference >= threshold).astype(np.uint8)
    binary = cv2.bitwise_and(binary, mask)
    # морфология: удаляем лишние пиксели и связываем ближкие, чтобы выделить корректно зону
    kernel_open = np.ones((3, 3), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
    kernel_close = np.ones((5, 5), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
    binary = cv2.bitwise_and(binary, mask)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    findings = []

    for label in range(1, num_labels):
        x, y, w, h, area = map(int, stats[label])
        if area < min_area: # слишком мало пикселей
            continue

        region_mask = labels == label
        score = float(np.mean(difference[region_mask]))
        score = float(np.clip(score, 0.0, 1.0))
        findings.append(RawFinding(type="visual_change", bbox_xywh=(x, y, w, h), score=score, source="ssim"))

    return findings
