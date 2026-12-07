"""Decode a photo in memory into an upright BGR array.

- Only JPEG and PNG are accepted, identified by their leading bytes (the
  declared content type is ignored).
- The pixel count is checked from the header before any pixel is decoded.
- Pixels are decoded with OpenCV, the same decoder Ultralytics uses for image
  files (the OC-3 trial scored files), with the EXIF orientation ignored.
- The EXIF orientation tag is then applied explicitly, so the result is the
  upright image and box coordinates are relative to it. No other metadata
  survives: the output is a bare pixel array.

Nothing is written to disk.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import config

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXIF_ORIENTATION = 0x0112


class PhotoError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class DecodedPhoto:
    bgr: np.ndarray  # (H, W, 3) uint8, upright
    width: int
    height: int
    source_bytes: int
    orientation: int


def sniff_type(data: bytes) -> str | None:
    if data.startswith(JPEG_MAGIC):
        return "jpeg"
    if data.startswith(PNG_MAGIC):
        return "png"
    return None


def apply_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation value (1-8), matching PIL.ImageOps.exif_transpose."""
    if orientation == 2:
        out = arr[:, ::-1]
    elif orientation == 3:
        out = arr[::-1, ::-1]
    elif orientation == 4:
        out = arr[::-1, :]
    elif orientation == 5:
        out = arr.transpose(1, 0, 2)
    elif orientation == 6:
        out = np.rot90(arr, k=-1)
    elif orientation == 7:
        out = np.rot90(arr, k=2).transpose(1, 0, 2)
    elif orientation == 8:
        out = np.rot90(arr, k=1)
    else:
        out = arr
    return np.ascontiguousarray(out)


def decode_photo(field: str, data: bytes) -> DecodedPhoto:
    if len(data) == 0:
        raise PhotoError(400, "missing_photo", f"{field}: empty file")
    if len(data) > config.MAX_PHOTO_BYTES:
        raise PhotoError(413, "too_large", f"{field}: over {config.MAX_PHOTO_BYTES} bytes")
    kind = sniff_type(data)
    if kind is None:
        raise PhotoError(415, "unsupported_type", f"{field}: only JPEG or PNG")

    # Header only: size and orientation, no pixel decode.
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            try:
                orientation = int(im.getexif().get(EXIF_ORIENTATION, 1) or 1)
            except Exception:
                orientation = 1
    except Exception:
        raise PhotoError(422, "undecodable_image", f"{field}: cannot read image header") from None
    if w * h > config.MAX_PHOTO_PIXELS:
        raise PhotoError(413, "too_large", f"{field}: over {config.MAX_PHOTO_PIXELS} pixels")
    if orientation not in range(1, 9):
        orientation = 1

    buf = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise PhotoError(422, "undecodable_image", f"{field}: cannot decode image")
    bgr = apply_orientation(bgr, orientation)
    height, width = bgr.shape[:2]
    return DecodedPhoto(
        bgr=bgr, width=width, height=height, source_bytes=len(data), orientation=orientation
    )
