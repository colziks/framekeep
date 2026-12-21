"""Общий формат HTTP-ошибок Backend."""

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .. import errors
from ..schemas import ErrorDetail, ErrorResponse

_ERROR_CODES = {
    errors.NotFound: (404, "not_found"),
    errors.ReportNotReady: (409, "report_not_ready"),
    errors.UploadTooLarge: (413, "upload_too_large"),
    errors.InvalidImage: (415, "invalid_image"),
    errors.InvalidRequest: (422, "validation_error"),
}


def _response(status: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(detail=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status, content=body.model_dump())


async def service_error(_request: Request, error: errors.ServiceError) -> JSONResponse:
    status, code = _ERROR_CODES[type(error)]
    return _response(status, code, str(error))


async def validation_error(_request: Request, _error: RequestValidationError) -> JSONResponse:
    return _response(422, "validation_error", "Некорректные данные запроса.")
