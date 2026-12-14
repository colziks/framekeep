"""Проверка HTTP-процесса Backend."""

from fastapi import APIRouter

from ..config import get_settings
from ..schemas import Health

router = APIRouter()


@router.get("/health", operation_id="health")
def health() -> Health:
    """Вызывает get_settings и возвращает статус процесса и настроенный режим ML."""
    return Health(model_mode=get_settings().model_mode)
