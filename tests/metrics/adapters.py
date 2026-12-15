"""Адаптеры harness к реальному CV-пайплайну (ml/ml_app/cv). Импорт ml_app отложен до вызова.

Пайплайн возвращает PipelineResult с bbox в рабочем кадре (ширина work_width). Масштаб к исходнику считаем
по реальной ширине исходного кадра, а не по scale_to_original: так оценка не зависит от того, в какую сторону
определён этот коэффициент в контракте.
"""
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]


def _read(path: str):
    p = Path(path)
    img = cv2.imread(str(p if p.is_absolute() else ROOT / p))  # IMREAD_COLOR применяет EXIF-ориентацию
    if img is None:
        raise FileNotFoundError(path)
    return img


def result_to_raw(result, orig_width: int) -> dict:
    """PipelineResult (или совместимый объект) -> словарь предиктора harness."""
    return {
        "status": result.status,
        "algo_version": result.algo_version,
        "scale_to_original": orig_width / result.coordinate_space.width,
        "findings": [{"bbox_xywh": list(f.bbox_xywh), "score": f.score} for f in result.findings],
    }


def pipeline_compare(ref_path: str, cand_path: str, work_width: int = 960, mode: str = "classical",
                     seed: int = 42) -> dict:
    """E2 при mode=classical (выравнивание + SSIM + ранжирование), E3 при mode=detector."""
    from ml_app.cv import pipeline

    ref, cand = _read(ref_path), _read(cand_path)
    return result_to_raw(pipeline.compare(ref, cand, work_width, mode, seed), ref.shape[1])
