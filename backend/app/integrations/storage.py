"""Чтение и запись файлов на локальных томах."""

from dataclasses import dataclass
from io import SEEK_CUR
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from uuid import UUID

from PIL import Image

from ..errors import InvalidImage, NotFound, UploadTooLarge
from ..schemas import ArtifactKind

_PNG_IEND = bytes.fromhex("00000000 49454e44 ae426082")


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
                raise UploadTooLarge
            target.write(chunk)


def _decode_frame(path: Path) -> StoredFrame:
    try:
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            image.load()
            if image.format == "PNG":
                _verify_png(path)
            return StoredFrame(*image.size)
    except (OSError, ValueError, SyntaxError, IndexError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Ожидается корректное изображение PNG, JPEG или WebP.") from exc


def _verify_png(path: Path) -> None:
    with path.open("rb") as stream, Image.open(stream, formats=("PNG",)) as png:
        png.verify()
        # Pillow останавливается после 8-байтового заголовка первого IEND, перед CRC.
        stream.seek(-8, SEEK_CUR)
        if stream.read(len(_PNG_IEND) + 1) != _PNG_IEND:
            raise ValueError("Повреждён завершающий блок PNG.")


def remove_frame(root: Path, frame_id: UUID) -> None:
    (root / str(frame_id)).unlink(missing_ok=True)


def artifact_path(root: Path, comparison_id: UUID, kind: ArtifactKind) -> Path:
    path = root / str(comparison_id) / f"{kind}.png"
    if not path.is_file():
        raise NotFound("Превью не найдено.")
    return path
