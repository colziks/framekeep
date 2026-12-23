"""Чтение исходных кадров и публикация рабочих PNG."""

from pathlib import Path
from uuid import UUID, uuid4

import cv2
import numpy as np

from .cv.types import Image
from .schemas import ArtifactKind


def get_frame_path(root: Path, frame_id: UUID) -> Path:
    """Находит существующий исходник по UUID."""
    path = root / str(frame_id)

    if not path.is_file():
        raise FileNotFoundError(f"Кадр {frame_id} не найден.")

    return path


def load_frame(root: Path, frame_id: UUID) -> Image:
    """Декодирует исходник в трехканальный BGR-массив."""
    path = get_frame_path(root, frame_id)

    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)

    if data.size == 0:
        raise ValueError(f"Пустой файл: {frame_id}")

    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Не удалось декодировать кадр {frame_id}.")

    return image


def publish_artifacts(
    root: Path,
    job_id: UUID,
    images: dict[ArtifactKind, Image],
) -> list[ArtifactKind]:
    """Публикует рабочие PNG через временные файлы."""
    target_dir = root / str(job_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    temporary: dict[ArtifactKind, Path] = {}
    published: list[ArtifactKind] = []

    try:
        for kind, image in images.items():
            success, encoded = cv2.imencode(".png", image)

            if not success:
                raise ValueError(f"Ошибка кодирования {kind.value}.")

            temp_path = target_dir / f".{kind.value}-{uuid4()}.tmp"
            temporary[kind] = temp_path
            temp_path.write_bytes(encoded.tobytes())

        for kind, temp_path in temporary.items():
            final_path = target_dir / f"{kind.value}.png"
            temp_path.replace(final_path)
            published.append(kind)

        return published

    except Exception:
        for kind in published:
            (target_dir / f"{kind.value}.png").unlink(missing_ok=True)
        raise

    finally:
        for temp_path in temporary.values():
            temp_path.unlink(missing_ok=True)
