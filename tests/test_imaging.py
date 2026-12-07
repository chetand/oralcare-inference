import io

import numpy as np
import pytest
from PIL import Image, ImageOps

from app import config
from app.imaging import PhotoError, apply_orientation, decode_photo, sniff_type

from .conftest import make_image_bytes


@pytest.mark.parametrize("orientation", range(1, 9))
def test_orientation_matches_pil_exif_transpose(orientation):
    # Lossless PNG so pixels can be compared exactly.
    data = make_image_bytes(w=7, h=4, fmt="PNG", orientation=orientation)
    with Image.open(io.BytesIO(data)) as im:
        expected_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    photo = decode_photo("upper", data)
    assert photo.orientation == orientation
    got_rgb = photo.bgr[:, :, ::-1]
    assert got_rgb.shape == expected_rgb.shape
    assert (photo.width, photo.height) == (expected_rgb.shape[1], expected_rgb.shape[0])
    np.testing.assert_array_equal(got_rgb, expected_rgb)


def test_jpeg_rotated_by_exif_reports_upright_size():
    data = make_image_bytes(w=64, h=48, fmt="JPEG", orientation=6)
    photo = decode_photo("lower", data)
    assert (photo.width, photo.height) == (48, 64)
    assert photo.bgr.flags["C_CONTIGUOUS"]


def test_apply_orientation_identity():
    a = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    np.testing.assert_array_equal(apply_orientation(a, 1), a)


def test_sniff_type():
    assert sniff_type(make_image_bytes(fmt="JPEG")) == "jpeg"
    assert sniff_type(make_image_bytes(fmt="PNG")) == "png"
    assert sniff_type(b"GIF89a....") is None


def test_unsupported_type_rejected():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="GIF")
    with pytest.raises(PhotoError) as e:
        decode_photo("upper", buf.getvalue())
    assert (e.value.status, e.value.code) == (415, "unsupported_type")


def test_too_many_bytes_rejected():
    data = b"\xff\xd8\xff" + b"\0" * config.MAX_PHOTO_BYTES
    with pytest.raises(PhotoError) as e:
        decode_photo("upper", data)
    assert (e.value.status, e.value.code) == (413, "too_large")


def test_too_many_pixels_rejected_before_decode(monkeypatch):
    monkeypatch.setattr(config, "MAX_PHOTO_PIXELS", 100)
    with pytest.raises(PhotoError) as e:
        decode_photo("upper", make_image_bytes(w=20, h=10))
    assert (e.value.status, e.value.code) == (413, "too_large")


def test_truncated_jpeg_is_undecodable():
    data = make_image_bytes(w=64, h=64)[:40]
    with pytest.raises(PhotoError) as e:
        decode_photo("upper", data)
    assert e.value.status == 422


def test_empty_photo_rejected():
    with pytest.raises(PhotoError) as e:
        decode_photo("upper", b"")
    assert e.value.code == "missing_photo"
