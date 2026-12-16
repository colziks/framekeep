"""Очередь ML и состояние заданий в одном процессе."""

from __future__ import annotations

import logging
from _thread import LockType
from dataclasses import dataclass, field
from queue import Queue
from threading import Lock
from uuid import UUID

from . import files
from .config import Settings
from .cv import pipeline
from .schemas import (
    ArtifactKind,
    JobFailure,
    JobIn,
    JobResult,
    JobState,
    JobStatus,
)

logger = logging.getLogger(__name__)


class JobError(Exception):
    """Доменная ошибка при работе с заданием."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass
class JobRecord:
    payload: JobIn
    status: JobStatus
    result: JobResult | None = None


@dataclass
class JobStore:
    records: dict[UUID, JobRecord] = field(
        default_factory=dict
    )
    pending: Queue[UUID | None] = field(default_factory=Queue)
    lock: LockType = field(default_factory=Lock)


def submit_job(
    store: JobStore,
    settings: Settings,
    payload: JobIn,
) -> JobStatus:
    """Регистрирует задание и ставит его в очередь один раз."""

    with store.lock:
        existing = store.records.get(payload.job_id)

        # Повторный запрос с существующим UUID.
        if existing is not None:
            if existing.payload != payload:
                raise JobError(
                    409,
                    "job_conflict",
                    "Для этого UUID уже зарегистрирована другая пара.",
                )

            return existing.status.model_copy(deep=True)

        # Нельзя сравнивать кадр с самим собой.
        if payload.reference_frame_id == payload.candidate_frame_id:
            raise JobError(
                422,
                "same_frames",
                "UUID исходных кадров должны различаться.",
            )

        # Проверяем наличие обоих исходников.
        try:
            files.get_frame_path(
                settings.uploads_dir,
                payload.reference_frame_id,
            )
            files.get_frame_path(
                settings.uploads_dir,
                payload.candidate_frame_id,
            )
        except FileNotFoundError as exc:
            raise JobError(
                404,
                "frame_not_found",
                str(exc),
            ) from exc

        status = JobStatus(
            job_id=payload.job_id,
            status=JobState.queued,
            error=None,
        )

        store.records[payload.job_id] = JobRecord(
            payload=payload.model_copy(deep=True),
            status=status,
        )

        store.pending.put(payload.job_id)

        return status.model_copy(deep=True)


def get_job_status(
    store: JobStore,
    job_id: UUID,
) -> JobStatus:
    """Возвращает снимок текущего состояния задания."""

    with store.lock:
        record = store.records.get(job_id)

        if record is None:
            raise JobError(
                404,
                "job_not_found",
                "Задание не найдено.",
            )

        return record.status.model_copy(deep=True)


def get_job_result(
    store: JobStore,
    job_id: UUID,
) -> JobResult:
    """Возвращает результат завершенного задания."""

    with store.lock:
        record = store.records.get(job_id)

        if record is None:
            raise JobError(
                404,
                "job_not_found",
                "Задание не найдено.",
            )

        if record.status.status not in (
            JobState.done,
            JobState.needs_manual_alignment,
        ) or record.result is None:
            raise JobError(
                409,
                "result_not_ready",
                "Результат задания недоступен.",
            )

        return record.result.model_copy(deep=True)


def process_job(
    store: JobStore,
    settings: Settings,
    job_id: UUID,
) -> None:
    """Выполняет одно задание и сохраняет результат."""

    with store.lock:
        record = store.records.get(job_id)

        if record is None:
            return

        # Защита от повторной обработки.
        if record.status.status != JobState.queued:
            return

        payload = record.payload.model_copy(deep=True)

        record.status = JobStatus(
            job_id=job_id,
            status=JobState.running,
            error=None,
        )

    try:
        # 1. Загружаем исходные изображения.
        reference = files.load_frame(
            settings.uploads_dir,
            payload.reference_frame_id,
        )

        candidate = files.load_frame(
            settings.uploads_dir,
            payload.candidate_frame_id,
        )

        # 2. Запускаем CV-пайплайн.
        comparison = pipeline.compare(
            reference=reference,
            candidate=candidate,
            work_width=settings.work_width,
            mode=settings.model_mode,
            seed=settings.seed,
        )

        artifacts: list[ArtifactKind] = []

        # 3. Проверяем результат выравнивания.
        if comparison.status == "done":
            expected = set(ArtifactKind)

            if comparison.alignment.status != "ok":
                raise ValueError(
                    "Invalid alignment status for completed job"
                )

            if set(comparison.images) != expected:
                raise ValueError(
                    "Pipeline did not return all required images"
                )

            # 4. Публикуем все рабочие PNG.
            artifacts = files.publish_artifacts(
                settings.artifacts_dir,
                job_id,
                comparison.images,
            )

            if (
                len(artifacts) != len(expected)
                or set(artifacts) != expected
            ):
                raise ValueError(
                    "Not all required artifacts were published"
                )

        elif comparison.status == "needs_manual_alignment":
            if (
                comparison.alignment.status
                != "needs_manual_alignment"
                or comparison.findings
                or comparison.images
            ):
                raise ValueError(
                    "Invalid manual alignment result"
                )

        else:
            raise ValueError("Unknown pipeline status")

        # 5. Формируем результат для HTTP API.
        result = JobResult(
            job_id=job_id,
            status=comparison.status,
            algo_version=comparison.algo_version,
            alignment=comparison.alignment,
            coordinate_space=comparison.coordinate_space,
            findings=comparison.findings,
            artifacts=artifacts,
        )

        # 6. Записываем терминальное состояние.
        with store.lock:
            record.result = result
            record.status = JobStatus(
                job_id=job_id,
                status=JobState(comparison.status),
                error=None,
            )

    except Exception as exc:
        logger.exception("ML job %s failed", job_id)

        if isinstance(exc, FileNotFoundError):
            code = "frame_not_found"
            message = str(exc)
        else:
            code = "processing_failed"
            message = "Не удалось выполнить обработку задания."

        with store.lock:
            record.result = None
            record.status = JobStatus(
                job_id=job_id,
                status=JobState.failed,
                error=JobFailure(
                    code=code,
                    message=message,
                ),
            )


def run_worker(
    store: JobStore,
    settings: Settings,
) -> None:
    """Последовательно обрабатывает задания до сигнала остановки."""

    while True:
        job_id = store.pending.get()

        try:
            if job_id is None:
                return

            process_job(store, settings, job_id)
        finally:
            store.pending.task_done()
