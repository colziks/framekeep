"""Настройки запуска ML."""

import os
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from .schemas import ModelMode


@dataclass(frozen=True)
class Settings:
    model_mode: ModelMode
    work_width: int
    seed: int
    uploads_dir: Path
    artifacts_dir: Path


def get_settings() -> Settings:
    """Читает параметры окружения через os.getenv и возвращает настройки ML."""
    return Settings(
        model_mode=TypeAdapter(ModelMode).validate_python(os.getenv("MODEL_MODE", "classical")),
        work_width=int(os.getenv("WORK_WIDTH", "960")),
        seed=int(os.getenv("SEED", "42")),
        uploads_dir=Path(os.getenv("UPLOADS_DIR", "../uploads")),
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", "../artifacts")),
    )
