"""Run the real service in a fresh process and report its peak memory.

Used by tests/test_model_real.py; can also be run by hand:
    OC_WEIGHTS_PATH=... python -m tests.memory_probe <image> [<image>]

Prints one JSON line: peak RSS after startup, after two ordinary photos, and
after two worst-case photos (just under 40 MP and 8 MB each).
"""

from __future__ import annotations

import io
import json
import sys

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.logs import peak_rss_mb
from app.main import create_app

FORM = {"threshold_version": "v1", "settings_version": "probe"}


def worst_case_jpeg(src: bytes) -> bytes:
    """A real photo upscaled to just under 40 MP, kept under 8 MB."""
    with Image.open(io.BytesIO(src)) as im:
        im = im.convert("RGB")
        scale = (config.MAX_PHOTO_PIXELS * 0.99 / (im.width * im.height)) ** 0.5
        big = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    for quality in (90, 80, 70, 60, 50):
        buf = io.BytesIO()
        big.save(buf, format="JPEG", quality=quality)
        if buf.tell() <= config.MAX_PHOTO_BYTES:
            return buf.getvalue()
    raise RuntimeError("could not make a worst-case JPEG under the byte limit")


def main(paths: list[str]) -> None:
    photos = [open(p, "rb").read() for p in paths]
    upper, lower = photos[0], photos[-1]
    out: dict[str, object] = {}
    with TestClient(create_app()) as client:
        out["after_startup_mb"] = peak_rss_mb()
        r = client.post("/v1/analyze", data=FORM, files={"upper": ("u.jpg", upper), "lower": ("l.jpg", lower)})
        assert r.status_code == 200, r.text
        out["normal_timing_ms"] = r.json()["timing_ms"]
        out["after_normal_mb"] = peak_rss_mb()
        wu, wl = worst_case_jpeg(upper), worst_case_jpeg(lower)
        with Image.open(io.BytesIO(wu)) as im:
            out["worst_case_pixels"] = im.width * im.height
        out["worst_case_bytes"] = max(len(wu), len(wl))
        r = client.post("/v1/analyze", data=FORM, files={"upper": ("u.jpg", wu), "lower": ("l.jpg", wl)})
        assert r.status_code == 200, r.text
        out["worst_timing_ms"] = r.json()["timing_ms"]
        out["after_worst_case_mb"] = peak_rss_mb()
    out["platform"] = sys.platform
    print("MEMORY_PROBE " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
