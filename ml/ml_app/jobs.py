"""Очередь ML и состояние заданий в одном процессе."""

from __future__ import annotations

from _thread import LockType
from dataclasses import dataclass, field
from queue import Queue
from threading import Lock
from uuid import UUID

from .config import Settings
from .schemas import JobIn, JobResult, JobStatus


@dataclass
class JobRecord:
    payload: JobIn
    status: JobStatus
    result: JobResult | None = None


@dataclass
class JobStore:
    records: dict[UUID, JobRecord] = field(default_factory=dict)
    pending: Queue[UUID] = field(default_factory=Queue)
    lock: LockType = field(default_factory=Lock)


def submit_job(store: JobStore, settings: Settings, payload: JobIn) -> JobStatus:
    """Регистрирует пару кадров и ставит её в очередь ровно один раз в процессе.

    Args:
        store: Хранилище задач и очередь процесса.
        settings: Настройки каталога исходников.
        payload: UUID задания и двух исходников.
    Returns:
        Состояние принятого или уже зарегистрированного задания.
    Calls:
        files.get_frame_path для новых заданий, затем Queue.put под защитой store.lock.
    """
    # TODO
    raise NotImplementedError


def get_job_status(store: JobStore, job_id: UUID) -> JobStatus:
    """Читает снимок состояния.

    Args:
        store: Хранилище задач процесса.
        job_id: UUID задания.
    Returns:
        Состояние или доменная ошибка неизвестного задания.
    Calls:
        Чтение JobRecord под store.lock.
    """
    # TODO
    raise NotImplementedError


def get_job_result(store: JobStore, job_id: UUID) -> JobResult:
    """Возвращает только готовый или требующий ручного выравнивания результат.

    Args:
        store: Хранилище задач процесса.
        job_id: UUID задания.
    Returns:
        Итог обработки или доменная ошибка для неизвестной либо неготовой задачи.
    Calls:
        Чтение JobRecord под store.lock.
    """
    # TODO
    raise NotImplementedError


def process_job(store: JobStore, settings: Settings, job_id: UUID) -> None:
    """Выполняет одно задание и обновляет его статус.

    Args:
        store: Хранилище задач процесса.
        settings: Каталоги файлов и параметры обработки.
        job_id: UUID следующего задания из очереди.
    Returns:
        None после записи терминального состояния.
    Calls:
        files.load_frame, cv.pipeline.compare и files.publish_artifacts. При исключении сохраняет failed.
    """
    # TODO
    raise NotImplementedError


def run_worker(store: JobStore, settings: Settings) -> None:
    """Обрабатывает задания в порядке очереди до остановки процесса.

    Args:
        store: Хранилище задач и очередь процесса.
        settings: Параметры обработки.
    Returns:
        None после остановки обработчика.
    Calls:
        Queue.get, process_job и Queue.task_done.
    """
    # TODO
    raise NotImplementedError
