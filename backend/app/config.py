"""Настройки из переменных окружения. Единое место для флагов и порогов."""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_mode: str = field(default_factory=lambda: os.getenv("MODEL_MODE", "classical"))
    max_upload_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "30")) * 1024 * 1024)
    work_width: int = field(default_factory=lambda: int(os.getenv("WORK_WIDTH", "960")))
    uploads_dir: Path = field(default_factory=lambda: Path(os.getenv("UPLOADS_DIR", "uploads")))
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", "framekeep.db"))
    cors_origins: list[str] = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    )
    seed: int = field(default_factory=lambda: int(os.getenv("SEED", "42")))


def get_settings() -> Settings:
    return Settings()
