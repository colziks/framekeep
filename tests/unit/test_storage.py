from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from app.errors import InvalidImage, UploadTooLarge
from app.integrations import storage

from tests.fixtures.images import image_bytes


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
def test_save_frame_preserves_original_at_size_limit(tmp_path: Path, image_format: str) -> None:
    data = image_bytes(image_format)
    frame_id = uuid4()

    frame = storage.save_frame(tmp_path, frame_id, BytesIO(data), max_bytes=len(data))

    assert frame == storage.StoredFrame(16, 12)
    assert (tmp_path / str(frame_id)).read_bytes() == data


def _png_with_bad_idat_crc() -> bytes:
    data = bytearray(image_bytes())
    data[-13] ^= 1  # Последний байт CRC блока IDAT перед 12-байтовым IEND.
    return bytes(data)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"invalid", id="invalid"),
        pytest.param(image_bytes("GIF"), id="gif"),
        pytest.param(image_bytes()[:45], id="truncated-idat"),
        pytest.param(image_bytes()[:-12], id="missing-iend"),
        pytest.param(image_bytes()[:-1], id="truncated-iend-crc"),
        pytest.param(_png_with_bad_idat_crc(), id="bad-idat-crc"),
    ],
)
def test_invalid_image_leaves_no_files(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(InvalidImage):
        storage.save_frame(tmp_path, uuid4(), BytesIO(data), max_bytes=len(data))
    assert not list(tmp_path.iterdir())


def test_oversized_upload_stops_reading_at_first_extra_byte(tmp_path: Path) -> None:
    stream = BytesIO(image_bytes())
    with pytest.raises(UploadTooLarge):
        storage.save_frame(tmp_path, uuid4(), stream, max_bytes=8)
    assert stream.tell() == 9
    assert not list(tmp_path.iterdir())


def test_interrupted_upload_does_not_publish_partial_file(tmp_path: Path) -> None:
    class BrokenStream(BytesIO):
        def read(self, size: int = -1) -> bytes:
            if self.tell():
                raise ConnectionResetError
            return super().read(12)

    with pytest.raises(ConnectionResetError):
        storage.save_frame(tmp_path, uuid4(), BrokenStream(image_bytes()), max_bytes=1024)
    assert not list(tmp_path.iterdir())
