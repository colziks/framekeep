"""Ограничение размера кадра при разборе multipart."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AsyncExitStack

from fastapi import Request, UploadFile
from pydantic import BaseModel, ValidationError, field_validator
from starlette.formparsers import MultiPartException, MultiPartParser

from ..errors import InvalidRequest, UploadTooLarge
from ..schemas import TimecodeMs
from .dependencies import SettingsDep


class TakeUpload(BaseModel):
    file: UploadFile
    timecode_ms: TimecodeMs | None = None

    @field_validator("timecode_ms", mode="before")
    @classmethod
    def _empty_timecode(cls, value: object) -> object:
        return None if value == "" else value


class _FrameParser(MultiPartParser):
    def __init__(self, request: Request, limit: int) -> None:
        super().__init__(request.headers, self._checked_stream(request), max_files=1, max_fields=1)
        self.remaining = limit
        self._complete = False

    def on_end(self) -> None:
        self._complete = True

    async def _checked_stream(self, request: Request) -> AsyncGenerator[bytes, None]:
        async for chunk in request.stream():
            yield chunk
        # При ошибке чтения Starlette закрывает и незавершённые файлы.
        if not self._complete:
            raise MultiPartException("Нет завершающей границы multipart.")

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        # Starlette применяет max_part_size только к текстовым полям.
        if self._current_part.file is not None:
            self.remaining -= end - start
            if self.remaining < 0:
                raise UploadTooLarge
        super().on_part_data(data, start, end)


async def read_upload(request: Request, settings: SettingsDep) -> AsyncIterator[TakeUpload]:
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "multipart/form-data":
        raise InvalidRequest("Ожидается multipart/form-data.")
    async with AsyncExitStack() as stack:
        try:
            form = await _FrameParser(request, settings.max_upload_bytes).parse()
            stack.push_async_callback(form.close)
            upload = TakeUpload.model_validate(form)
        except (MultiPartException, ValidationError) as exc:
            raise InvalidRequest("Некорректные данные загрузки.") from exc
        yield upload
