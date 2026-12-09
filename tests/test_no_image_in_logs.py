"""The logs never contain photo bytes, base64, hex, or the uploaded filename."""

from __future__ import annotations

import base64
import json
import logging

from app import config
from app.logs import log

from .conftest import FakeDetector, make_image_bytes

FILENAME = "zz-private-filename-7731.jpg"


def image_fingerprints(data: bytes) -> list[bytes]:
    """Byte strings that would appear in a log if any part of the image leaked."""
    probes: list[bytes] = []
    for start in range(64, len(data) - 64, max(1, len(data) // 16)):
        chunk = data[start : start + 24]
        probes.append(chunk)  # raw
        probes.append(chunk.hex().encode())  # hex
    b64 = base64.b64encode(data)
    for shift in range(3):  # base64 of the image at any alignment
        shifted = base64.b64encode(data[shift:])
        for start in range(64, len(shifted) - 64, max(1, len(shifted) // 16)):
            probes.append(shifted[start : start + 32])
    probes.append(b64[100:132])
    probes.append(base64.urlsafe_b64encode(data)[100:132])
    return probes


def assert_clean(captured: bytes, data: bytes) -> None:
    assert FILENAME.encode() not in captured
    for probe in image_fingerprints(data):
        assert probe not in captured, "image content found in log output"


def run_requests(client, data: bytes) -> None:
    form = {"threshold_version": "v1", "settings_version": "s1", "request_id": "r1"}
    three = {v: (FILENAME, data, "image/jpeg") for v in ("front", "upper", "lower")}
    ok = client.post("/v1/analyze", data=form, files=three)
    assert ok.status_code == 200
    bad = client.post(
        "/v1/analyze",
        data=form,
        files={"upper": (FILENAME, data, "image/jpeg"), "left": (FILENAME, data, "image/jpeg")},
    )
    assert bad.status_code == 400
    bad_thr = client.post(
        "/v1/analyze",
        data={**form, "threshold_version": "nope"},
        files={"upper": (FILENAME, data, "image/jpeg")},
    )
    assert bad_thr.status_code == 422
    corrupt = data[: len(data) // 3]
    client.post("/v1/analyze", data=form, files={"lower": (FILENAME, corrupt, "image/jpeg")})
    mixed = client.post(
        "/v1/analyze",
        data=form,
        files={
            "front": (FILENAME, data, "image/jpeg"),
            "upper": (FILENAME, data, "image/jpeg"),
            "lower": (FILENAME, corrupt, "image/jpeg"),
        },
    )
    assert mixed.status_code == 200  # per-photo error, others scored


def test_no_image_in_logs_fake_model(client_factory, capfd, caplog):
    caplog.set_level(logging.DEBUG)
    data = make_image_bytes(320, 240, seed=7)
    client = client_factory(FakeDetector())
    run_requests(client, data)

    class Boom(FakeDetector):
        def predict(self, bgr, conf=config.CONF_FLOOR):
            raise ValueError(bytes(data[:200]))  # an exception carrying image bytes

    boom = client_factory(Boom())
    r = boom.post(
        "/v1/analyze",
        data={"threshold_version": "v1", "settings_version": "s1"},
        files={"upper": (FILENAME, data, "image/jpeg")},
    )
    assert r.status_code == 500
    assert data[64:88] not in r.content

    out, err = capfd.readouterr()
    captured = (out + err).encode("utf-8", "surrogateescape") + caplog.text.encode()
    assert b"analyze_ok" in captured  # the log really was captured
    assert_clean(captured, data)

    # Every log line is JSON with only scalar values.
    for line in out.splitlines():
        if line.startswith("{"):
            rec = json.loads(line)
            assert all(isinstance(v, (str, int, float, bool, type(None))) for v in rec.values())


def test_log_function_refuses_bytes_and_long_strings(capsys):
    data = make_image_bytes(64, 64)
    log(
        "probe",
        raw=data,
        mv=memoryview(data),
        b64=base64.b64encode(data).decode(),
        listed=[1, 2],
        ok="short",
    )
    rec = json.loads(capsys.readouterr().out)
    assert rec["raw"] == "<redacted: bytes>"
    assert rec["mv"] == "<redacted: memoryview>"
    assert rec["b64"].startswith("<redacted:")
    assert rec["listed"] == "<redacted: list>"
    assert rec["ok"] == "short"
