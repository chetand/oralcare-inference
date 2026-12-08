"""Load the AlphaDent weights once and run inference."""

from __future__ import annotations

import hashlib
import os
import platform
import threading
import time
from typing import Protocol

import numpy as np

from . import config
from .logs import log
from .scoring import Detections


class Detector(Protocol):
    """What the HTTP layer needs from a model (lets tests use a stand-in)."""

    class_names: dict[int, str]
    runtime: str

    def predict(self, bgr: np.ndarray, conf: float = config.CONF_FLOOR) -> Detections: ...


class WeightsError(RuntimeError):
    pass


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_ultralytics_env() -> None:
    # No network calls from the runtime: no update checks, no usage analytics.
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("YOLO_VERBOSE", "False")


class AlphaDentModel:
    def __init__(self, weights_path: str, expected_md5: str = config.WEIGHTS_MD5):
        t0 = time.perf_counter()
        if not os.path.isfile(weights_path):
            raise WeightsError(f"weights not found at {weights_path}")
        actual = file_md5(weights_path)
        if actual != expected_md5:
            raise WeightsError(f"weights MD5 {actual} != expected {expected_md5}")
        t_md5 = time.perf_counter()

        _prepare_ultralytics_env()
        import torch
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.utils import SETTINGS

        try:
            SETTINGS.update({"sync": False})
        except Exception:
            pass
        self._torch = torch
        self._threads = config.torch_threads()
        t_import = time.perf_counter()

        self._yolo = YOLO(weights_path, task="segment")
        names = {int(k): str(v) for k, v in self._yolo.names.items()}
        if sorted(names.values()) != sorted(config.EXPECTED_CLASSES):
            raise WeightsError(f"unexpected class map {names}")
        self.class_names = names
        self.runtime = (
            f"ultralytics {ultralytics.__version__}; torch {torch.__version__}; "
            f"python {platform.python_version()}"
        )
        self._lock = threading.Lock()
        t_load = time.perf_counter()

        # Warm-up on a blank image so the first real request is not the slowest.
        self.predict(np.zeros((config.IMGSZ, config.IMGSZ, 3), dtype=np.uint8))
        if self._threads:
            torch.set_num_threads(self._threads)
        t_warm = time.perf_counter()

        self.startup_ms = {
            "md5": round((t_md5 - t0) * 1000),
            "import": round((t_import - t_md5) * 1000),
            "load": round((t_load - t_import) * 1000),
            "warmup": round((t_warm - t_load) * 1000),
        }
        log(
            "model_ready",
            runtime=self.runtime,
            torch_threads=torch.get_num_threads(),
            md5_ms=self.startup_ms["md5"],
            import_ms=self.startup_ms["import"],
            load_ms=self.startup_ms["load"],
            warmup_ms=self.startup_ms["warmup"],
        )

    def predict(self, bgr: np.ndarray, conf: float = config.CONF_FLOOR) -> Detections:
        """bgr: upright (H, W, 3) uint8 in OpenCV's BGR order, as Ultralytics expects."""
        with self._lock:
            # Ultralytics resets torch's thread count to min(8, cpus - 1) when it
            # sets up its predictor on the first call; keep the configured value.
            if self._threads and self._torch.get_num_threads() != self._threads:
                self._torch.set_num_threads(self._threads)
            result = self._yolo.predict(
                bgr,
                imgsz=config.IMGSZ,
                iou=config.IOU,
                conf=conf,
                max_det=config.MAX_DET,
                rect=config.RECT,  # square 960 x 960 padding, as in the trial
                # Full precision: Ultralytics runs .pt models in FP32 on CPU.
                device="cpu",
                verbose=False,
            )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()
        return Detections(
            cls=boxes.cls.cpu().numpy().astype(np.int64),
            conf=boxes.conf.cpu().numpy().astype(np.float32),
            xyxyn=boxes.xyxyn.cpu().numpy().astype(np.float32),
        )
