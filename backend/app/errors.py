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
    pass


class InvalidImage(ServiceError):
    pass
