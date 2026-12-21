"""Небольшой кадр для проверки загрузки и выдачи изображений."""

from io import BytesIO

from PIL import Image


def image_bytes(image_format: str = "PNG") -> bytes:
    stream = BytesIO()
    Image.new("RGB", (16, 12)).save(stream, format=image_format)
    return stream.getvalue()
