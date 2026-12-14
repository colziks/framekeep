"""Общий формат HTTP-ошибок Backend."""

from typing import NoReturn

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..schemas import ErrorDetail, ErrorResponse


def unimplemented() -> NoReturn:
    """Завершает запрос к заглушке HTTP-ошибкой 501 через HTTPException."""
    raise HTTPException(501, detail={"code": "not_implemented", "message": "Операция пока не реализована."})


async def validation_error(_request: Request, _error: RequestValidationError) -> JSONResponse:
    """Принимает текущий запрос и ошибку FastAPI, сериализует ErrorResponse и возвращает HTTP 422."""
    error = ErrorResponse(detail=ErrorDetail(code="validation_error", message="Некорректные данные запроса."))
    return JSONResponse(status_code=422, content=error.model_dump())
