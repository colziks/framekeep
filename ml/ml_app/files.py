"""Чтение исходных кадров и публикация рабочих PNG."""

from pathlib import Path
from uuid import UUID

from .cv.types import Image
from .schemas import ArtifactKind


def get_frame_path(root: Path, frame_id: UUID) -> Path:
    """Находит существующий исходник по UUID.

    Args:
        root: Каталог тома исходников.
        frame_id: UUID файла без расширения.
    Returns:
        Путь к исходнику или ошибка отсутствия файла.
    Calls:
        Path.is_file.
    """
    # TODO
    raise NotImplementedError


def load_frame(root: Path, frame_id: UUID) -> Image:
    """Декодирует исходник для OpenCV.

    Args:
        root: Каталог тома исходников.
        frame_id: UUID исходного кадра.
    Returns:
        Трёхканальный BGR-массив uint8.
    Calls:
        get_frame_path и cv2.imdecode.
    """
    # TODO
    raise NotImplementedError


def publish_artifacts(root: Path, job_id: UUID, images: dict[ArtifactKind, Image]) -> list[ArtifactKind]:
    """Записывает рабочие изображения по UUID задания.

    Args:
        root: Каталог тома артефактов.
        job_id: UUID задания и каталога вывода.
        images: Рабочие изображения по виду артефакта.
    Returns:
        Виды полностью записанных PNG.
    Calls:
        cv2.imencode и атомарная замена файлов через Path.replace.
    """
    # TODO
    raise NotImplementedError
