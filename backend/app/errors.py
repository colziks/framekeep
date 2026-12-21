"""Ошибки предметной области. HTTP-коды определяет слой API."""


class ServiceError(Exception):
    pass


class NotFound(ServiceError):
    pass


class InvalidRequest(ServiceError):
    pass


class ReportNotReady(ServiceError):
    pass


class UploadTooLarge(ServiceError):
    def __init__(self) -> None:
        super().__init__("Размер кадра превышает лимит загрузки.")


class InvalidImage(ServiceError):
    pass
