"""Чтение и запись файлов на локальных томах."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from uuid import UUID

from PIL import Image

from ..errors import InvalidImage, NotFound, UploadTooLarge
from ..schemas import ArtifactKind


@dataclass(frozen=True)
class StoredFrame:
    width: int
    height: int


def save_frame(root: Path, frame_id: UUID, stream: BinaryIO, max_bytes: int) -> StoredFrame:
    """Публикует исходник по UUID только после полного декодирования."""
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as staging:
        path = Path(staging) / str(frame_id)
        _copy_limited(stream, path, max_bytes)
        frame = _decode_frame(path)
        path.replace(root / str(frame_id))
        return frame


def _copy_limited(stream: BinaryIO, path: Path, remaining: int) -> None:
    with path.open("wb") as target:
        while chunk := stream.read(min(1024 * 1024, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise UploadTooLarge("Размер кадра превышает лимит загрузки.")
            target.write(chunk)


def _decode_frame(path: Path) -> StoredFrame:
    try:
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            image.load()
            return StoredFrame(*image.size)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Ожидается корректное изображение PNG, JPEG или WebP.") from exc


def remove_frame(root: Path, frame_id: UUID) -> None:
    (root / str(frame_id)).unlink(missing_ok=True)


def artifact_path(root: Path, comparison_id: UUID, kind: ArtifactKind) -> Path:
    path = root / str(comparison_id) / f"{kind}.png"
    if not path.is_file():
        raise NotFound("Превью не найдено.")
    return path
