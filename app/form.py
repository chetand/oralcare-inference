"""In-memory multipart/form-data parsing.

FastAPI/Starlette's built-in form parser spools uploads over 1 MB to a
temporary file on disk. The photos must never touch disk, so the body is read
(size-capped) into memory and parsed here with python-multipart's low-level
parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from python_multipart.multipart import MultipartParser, parse_options_header

from . import config


class FormError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail


@dataclass
class ParsedForm:
    photos: dict[str, bytes] = field(default_factory=dict)
    text: dict[str, str] = field(default_factory=dict)


@dataclass
class _Part:
    headers: dict[bytes, bytes] = field(default_factory=dict)
    data: bytearray = field(default_factory=bytearray)


def parse_form(content_type: str | None, body: bytes) -> ParsedForm:
    if not content_type:
        raise FormError(415, "unsupported_type", "expected multipart/form-data")
    ctype, params = parse_options_header(content_type)
    boundary = params.get(b"boundary")
    if ctype != b"multipart/form-data" or not boundary:
        raise FormError(415, "unsupported_type", "expected multipart/form-data")

    parts: list[_Part] = []
    cur: dict[str, object] = {}

    def on_part_begin() -> None:
        cur["part"] = _Part()
        cur["hname"] = bytearray()
        cur["hvalue"] = bytearray()

    def on_part_data(data: bytes, start: int, end: int) -> None:
        part: _Part = cur["part"]  # type: ignore[assignment]
        part.data += data[start:end]
        if len(part.data) > config.MAX_PHOTO_BYTES:
            raise FormError(413, "too_large", f"a field is over {config.MAX_PHOTO_BYTES} bytes")

    def on_part_end() -> None:
        parts.append(cur["part"])  # type: ignore[arg-type]

    def on_header_field(data: bytes, start: int, end: int) -> None:
        cur["hname"] += data[start:end]  # type: ignore[operator]

    def on_header_value(data: bytes, start: int, end: int) -> None:
        cur["hvalue"] += data[start:end]  # type: ignore[operator]

    def on_header_end() -> None:
        part: _Part = cur["part"]  # type: ignore[assignment]
        part.headers[bytes(cur["hname"]).lower()] = bytes(cur["hvalue"])  # type: ignore[arg-type]
        cur["hname"] = bytearray()
        cur["hvalue"] = bytearray()

    parser = MultipartParser(
        boundary,
        {
            "on_part_begin": on_part_begin,
            "on_part_data": on_part_data,
            "on_part_end": on_part_end,
            "on_header_field": on_header_field,
            "on_header_value": on_header_value,
            "on_header_end": on_header_end,
        },
    )
    try:
        parser.write(body)
        parser.finalize()
    except FormError:
        raise
    except Exception:
        raise FormError(400, "malformed_form", "could not parse multipart body") from None

    form = ParsedForm()
    for part in parts:
        disp, dparams = parse_options_header(part.headers.get(b"content-disposition", b""))
        if disp != b"form-data" or b"name" not in dparams:
            raise FormError(400, "malformed_form", "part without a form-data name")
        name = dparams[b"name"].decode("utf-8", "replace")
        if name in config.PHOTO_FIELDS:
            if name in form.photos:
                raise FormError(400, "duplicate_field", f"{name} sent more than once")
            form.photos[name] = bytes(part.data)
        elif name in config.TEXT_FIELDS:
            if name in form.text:
                raise FormError(400, "duplicate_field", f"{name} sent more than once")
            try:
                value = part.data.decode("utf-8").strip()
            except UnicodeDecodeError:
                raise FormError(400, "invalid_field", f"{name} is not UTF-8 text") from None
            if len(value) > config.MAX_TEXT_FIELD_CHARS or not value.isprintable():
                raise FormError(400, "invalid_field", f"{name} must be short printable text")
            form.text[name] = value
        else:
            # Only the three scored views may be sent (D94, D98; D17 is
            # superseded): left and right, and anything else, are refused.
            # The field name is not echoed back or logged.
            raise FormError(
                400, "unexpected_field", "only front, upper, lower and the listed text fields"
            )
    return form
