"""Оркестрация ML, публикация артефактов и экспорт сравнений."""

from pathlib import Path
from uuid import UUID

from httpx import Client
from sqlalchemy.orm import Session

from ..config import Settings
from ..integrations.ml_client import JobResult
from ..schemas import ArtifactKind, Comparison, ComparisonIn, ComparisonReport


def create_comparison(session: Session, client: Client, payload: ComparisonIn) -> Comparison:
    """Принимает сравнение двух разных кадров одной сцены.

    Args:
        session: SQLAlchemy-сессия запроса.
        client: HTTP-клиент внутреннего ML API.
        payload: UUID эталонного и проверяемого кадров.
    Returns:
        Принятое сравнение в статусе queued.
    Calls:
        scene_repo.get_frame_scene_id, comparison_repo.insert_comparison, session.commit,
        затем ml_client.submit_job с UUID сравнения.
    """
    # TODO
    raise NotImplementedError


def get_comparison(session: Session, client: Client, comparison_id: UUID) -> Comparison:
    """Получает сохранённое состояние и синхронизирует незавершённое сравнение с ML.

    Args:
        session: SQLAlchemy-сессия запроса.
        client: HTTP-клиент внутреннего ML API.
        comparison_id: UUID сравнения.
    Returns:
        Актуальное или последнее сохранённое состояние сравнения.
    Calls:
        comparison_repo.get_comparison, ml_client.get_job_status, при 404 ml_client.submit_job,
        при готовности ml_client.get_job_result и save_result. Не держит блокировку во время HTTP.
    """
    # TODO
    raise NotImplementedError


def save_result(session: Session, comparison_id: UUID, result: JobResult) -> Comparison:
    """Атомарно сохраняет итог ML один раз и создаёт замечания с pending.

    Args:
        session: SQLAlchemy-сессия запроса.
        comparison_id: UUID сравнения и задания.
        result: Готовый ответ ML.
    Returns:
        Сохранённое сравнение с findings и относительными URL.
    Calls:
        comparison_repo.get_comparison с for_update, insert_findings, update_comparison и session.commit.
    """
    # TODO
    raise NotImplementedError


def get_artifact(session: Session, settings: Settings, comparison_id: UUID, kind: ArtifactKind) -> Path:
    """Проверяет доступность опубликованного артефакта сравнения.

    Args:
        session: SQLAlchemy-сессия запроса.
        settings: Настройки каталога рабочих изображений.
        comparison_id: UUID сравнения.
        kind: Вид PNG-изображения.
    Returns:
        Путь к готовому PNG.
    Calls:
        comparison_repo.get_comparison и storage.artifact_path.
    """
    # TODO
    raise NotImplementedError


def get_report(session: Session, comparison_id: UUID) -> ComparisonReport:
    """Формирует отчёт по готовому сравнению и текущему ревью.

    Args:
        session: SQLAlchemy-сессия запроса.
        comparison_id: UUID сравнения.
    Returns:
        Дата генерации, сравнение и итоги по статусам.
    Calls:
        comparison_repo.get_comparison и comparison_repo.list_findings.
    """
    # TODO
    raise NotImplementedError
