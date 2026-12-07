"""Structured JSON logs on stdout (Cloud Logging reads `severity` and `message`).

Safety rule, enforced in code: a log field may only be a bool, int, float,
None, or a short string. Bytes, arrays, dicts and long strings are refused,
so a photo (raw, base64 or hex) cannot reach the log by mistake.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

MAX_LOG_STRING = 128

_ALLOWED = (bool, int, float, type(None))


def _safe(key: str, value: Any) -> Any:
    if isinstance(value, _ALLOWED):
        return value
    if isinstance(value, str):
        if len(value) > MAX_LOG_STRING:
            return f"<redacted: {len(value)} chars>"
        return value
    # Anything else (bytes, bytearray, memoryview, numpy arrays, containers)
    # is never written.
    return f"<redacted: {type(value).__name__}>"


def log(event: str, severity: str = "INFO", **fields: Any) -> None:
    record: dict[str, Any] = {
        "severity": severity,
        "message": _safe("message", event),
        "time": round(time.time(), 3),
    }
    for key, value in fields.items():
        record[key] = _safe(key, value)
    sys.stdout.write(json.dumps(record, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MiB, if the platform reports it."""
    try:
        import resource  # Linux / macOS

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        return round(peak / 1024 if sys.platform != "darwin" else peak / 1048576, 1)
    except ImportError:
        pass
    try:
        import psutil  # Windows (installed with ultralytics)

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        return round(peak / 1048576, 1) if peak else None
    except Exception:
        return None
