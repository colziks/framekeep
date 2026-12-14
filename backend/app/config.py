"""Настройки запуска Backend."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import URL

from .schemas import ModelMode


@dataclass(frozen=True)
class Settings:
    model_mode: ModelMode = field(default_factory=lambda: ModelMode(os.getenv("MODEL_MODE", "classical")))
    max_upload_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "30")) * 1024 * 1024)
    uploads_dir: Path = field(default_factory=lambda: Path(os.getenv("UPLOADS_DIR", "../uploads")))
    artifacts_dir: Path = field(default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", "../artifacts")))
    ml_base_url: str = field(default_factory=lambda: os.getenv("ML_BASE_URL", "http://localhost:8001"))
    database_url: str | URL = field(default_factory=lambda: os.getenv("DATABASE_URL") or URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER", "framekeep"),
        password=os.getenv("POSTGRES_PASSWORD", "framekeep"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "framekeep"),
    ))
    cors_origins: list[str] = field(
        default_factory=lambda: [
            origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
            if origin.strip()
        ]
    )


def get_settings() -> Settings:
    """Возвращает настройки Backend из переменных окружения, читая их через Settings."""
    return Settings()
