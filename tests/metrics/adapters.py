"""Адаптеры harness к реальному CV-пайплайну (ml/ml_app/cv). Импорт ml_app отложен до вызова.

Пайплайн возвращает PipelineResult с bbox в рабочем кадре; harness получает его ширину и сам приводит рамки
к ширине разметки.
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _read(path: str):
    """Читает кадр через numpy: cv2.imread на Windows не открывает пути с кириллицей («Рабочий стол»).

    imdecode с IMREAD_COLOR, как и imread, применяет EXIF-ориентацию.
    """
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    try:
        data = np.fromfile(p, np.uint8)
    except OSError as e:
        raise FileNotFoundError(path) from e
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise FileNotFoundError(f"{path}: файл не найден или не является изображением")
    return img


def result_to_raw(result) -> dict:
    """PipelineResult (или совместимый объект) -> словарь предиктора harness."""
    return {
        "status": result.status,
        "algo_version": result.algo_version,
        "frame_width": result.coordinate_space.width,
        "findings": [{"bbox_xywh": list(f.bbox_xywh), "score": f.score} for f in result.findings],
    }


def pipeline_compare(ref_path: str, cand_path: str, work_width: int = 960, mode: str = "classical",
                     seed: int = 42) -> dict:
    """E2 при mode=classical (выравнивание + SSIM + ранжирование), E3 при mode=detector."""
    from ml_app.cv import pipeline

    ref, cand = _read(ref_path), _read(cand_path)
    return result_to_raw(pipeline.compare(ref, cand, work_width, mode, seed))
