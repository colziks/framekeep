"""Чтение и запись файлов на локальных томах."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from ..schemas import ArtifactKind


@dataclass(frozen=True)
class StoredFrame:
    width: int
    height: int


def save_frame(root: Path, frame_id: UUID, stream: BinaryIO, max_bytes: int) -> StoredFrame:
    """Проверяет и атомарно сохраняет исходник по UUID.

    Args:
        root: Каталог тома исходников.
        frame_id: UUID нового кадра.
        stream: Бинарный поток загруженного файла.
        max_bytes: Предельный размер файла в байтах.
    Returns:
        Ширина и высота декодированного кадра.
    Calls:
        Ограниченное копирование потока, Pillow для проверки содержимого и Path.replace.
    """
    # TODO
    raise NotImplementedError


def remove_frame(root: Path, frame_id: UUID) -> None:
    """Удаляет исходник при откате загрузки.

    Args:
        root: Каталог тома исходников.
        frame_id: UUID удаляемого кадра.
    Returns:
        None после удаления или при отсутствии файла.
    Calls:
        Path.unlink с missing_ok.
    """
    # TODO
    raise NotImplementedError


def artifact_path(root: Path, comparison_id: UUID, kind: ArtifactKind) -> Path:
    """Находит PNG по UUID сравнения и виду изображения.

    Args:
        root: Каталог тома артефактов.
        comparison_id: UUID сравнения.
        kind: Вид рабочего PNG.
    Returns:
        Путь к существующему PNG.
    Calls:
        Path.is_file для пути root / comparison_id / kind.png.
    """
    # TODO
    raise NotImplementedError
