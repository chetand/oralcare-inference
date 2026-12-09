"""HTTP layer: POST /v1/analyze and GET /healthz.

Access control is Google Cloud IAM: the service is deployed with
--no-allow-unauthenticated and only the Worker's invoker service account may
call it (a Google ID token on every request). The service itself holds no
secret.
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import config, thresholds
from .form import FormError, parse_form
from .imaging import PhotoError, decode_photo
from .logs import log, peak_rss_mb
from .model import AlphaDentModel, Detector
from .scoring import any_flagged, score_photo


def _default_detector() -> Detector:
    return AlphaDentModel(config.weights_path())


def _error(status: int, code: str, detail: str, request_id: str | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": code, "detail": detail}
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status, content=body)


def model_block(detector: Detector) -> dict[str, Any]:
    return {
        "name": config.MODEL_NAME,
        "weights_version": config.WEIGHTS_VERSION,
        "weights_md5": config.WEIGHTS_MD5,
        "runtime": detector.runtime,
        "imgsz": config.IMGSZ,
        "iou": config.IOU,
        "conf_floor": config.CONF_FLOOR,
        "padding": config.PADDING,
        "precision": "fp32",
    }


async def _read_body_capped(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise FormError(413, "too_large", f"request over {limit} bytes")
        except ValueError:
            raise FormError(400, "malformed_form", "bad content-length") from None
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > limit:
            raise FormError(413, "too_large", f"request over {limit} bytes")
    return bytes(buf)


def create_app(detector_factory: Callable[[], Detector] = _default_detector) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log("service_starting", service_version=config.SERVICE_VERSION)
        t0 = time.perf_counter()
        # A load failure (missing weights, MD5 mismatch, wrong class map)
        # stops the process, so a broken revision never becomes ready.
        app.state.detector = detector_factory()
        log(
            "service_ready",
            service_version=config.SERVICE_VERSION,
            startup_ms=round((time.perf_counter() - t0) * 1000),
            peak_rss_mb=peak_rss_mb(),
        )
        yield
        app.state.detector = None

    app = FastAPI(
        title="oralcare-inference",
        version=config.SERVICE_VERSION,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.detector = None

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        detector = app.state.detector
        if detector is None:
            return _error(503, "model_not_ready", "model is loading")
        return JSONResponse(
            {
                "status": "ok",
                "service_version": config.SERVICE_VERSION,
                "model": model_block(detector),
                "threshold_versions": dict(thresholds.APPROVED_THRESHOLDS),
            }
        )

    @app.post("/v1/analyze")
    async def analyze(request: Request) -> JSONResponse:
        t0 = time.perf_counter()
        detector = app.state.detector
        if detector is None:
            return _error(503, "model_not_ready", "model is loading")

        request_id: str | None = None
        try:
            body = await _read_body_capped(request, config.MAX_REQUEST_BYTES)
            form = parse_form(request.headers.get("content-type"), body)
            del body
            request_id = form.text.get("request_id") or uuid.uuid4().hex

            for name in ("threshold_version", "settings_version"):
                if not form.text.get(name):
                    raise FormError(400, "missing_field", f"{name} is required")
            threshold_version = form.text["threshold_version"]
            try:
                threshold = thresholds.resolve(threshold_version)
            except thresholds.UnknownThresholdVersion:
                raise FormError(
                    422, "unknown_threshold_version", "not an approved threshold version"
                ) from None

            if not form.photos:
                raise FormError(400, "missing_photo", "send at least one of front, upper, lower")

            # One photo at a time: bounded memory for three-photo requests.
            # A photo that passed the type and size checks but cannot be decoded
            # becomes a per-photo error object (D94): the other photos still
            # score. Any other photo error fails the whole request. If no sent
            # photo could be decoded, the call fails as a whole (422), so a 200
            # always means at least one photo was scored.
            photos: dict[str, Any] = {}
            scored = 0
            decode_s = 0.0
            inference_s = 0.0
            for name in config.PHOTO_FIELDS:
                data = form.photos.pop(name, None)
                if data is None:
                    photos[name] = None
                    continue
                t = time.perf_counter()
                try:
                    photo = decode_photo(name, data)
                except PhotoError as e:
                    if e.code != "undecodable_image":
                        raise
                    photos[name] = {"error": e.code}
                    continue
                finally:
                    del data
                decode_s += time.perf_counter() - t
                t = time.perf_counter()
                dets = await run_in_threadpool(detector.predict, photo.bgr)
                inference_s += time.perf_counter() - t
                photos[name] = score_photo(
                    dets, detector.class_names, threshold, photo.width, photo.height
                )
                photos[name]["_bytes"] = photo.source_bytes
                scored += 1
                del photo
            decode_ms = round(decode_s * 1000)
            inference_ms = round(inference_s * 1000)
            if scored == 0:
                raise PhotoError(422, "undecodable_image", "no sent photo could be decoded")
        except (FormError, PhotoError) as e:
            log(
                "analyze_rejected",
                severity="WARNING",
                request_id=request_id,
                status=e.status,
                error=e.code,
            )
            return _error(e.status, e.code, e.detail, request_id)
        except Exception as e:  # never echo internals or input
            log(
                "analyze_failed",
                severity="ERROR",
                request_id=request_id,
                error_type=type(e).__name__,
            )
            return _error(500, "internal_error", "inference failed", request_id)

        source_bytes = {
            n: (p.pop("_bytes") if p and "_bytes" in p else None) for n, p in photos.items()
        }
        total_ms = round((time.perf_counter() - t0) * 1000)
        flagged = any_flagged([p for p in photos.values() if p and "score" in p])
        response = {
            "request_id": request_id,
            "service_version": config.SERVICE_VERSION,
            "model": model_block(detector),
            "threshold": {"version": threshold_version, "value": threshold},
            "settings_version": form.text["settings_version"],
            "photos": photos,
            "flagged": flagged,
            "timing_ms": {"decode": decode_ms, "inference": inference_ms, "total": total_ms},
        }

        fields: dict[str, Any] = {}
        for name, p in photos.items():
            if p is None:
                fields[f"{name}_sent"] = False
                continue
            fields[f"{name}_sent"] = True
            if "score" not in p:
                fields[f"{name}_error"] = p["error"]
                continue
            fields[f"{name}_bytes"] = source_bytes[name]
            fields[f"{name}_w"] = p["width"]
            fields[f"{name}_h"] = p["height"]
            fields[f"{name}_score"] = round(p["score"], 6)
            fields[f"{name}_marked"] = p["marked_areas"]["count"]
            fields[f"{name}_flagged"] = p["flagged"]
        log(
            "analyze_ok",
            request_id=request_id,
            settings_version=form.text["settings_version"],
            threshold_version=threshold_version,
            service_version=config.SERVICE_VERSION,
            flagged=flagged,
            decode_ms=decode_ms,
            inference_ms=inference_ms,
            total_ms=total_ms,
            peak_rss_mb=peak_rss_mb(),
            **fields,
        )
        return JSONResponse(response)

    return app


app = create_app()
