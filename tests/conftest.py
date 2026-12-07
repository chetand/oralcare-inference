from __future__ import annotations

import io
import os
from typing import Callable

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.main import create_app
from app.scoring import Detections

CLASS_NAMES = {0: "Abrasion", 1: "Filling", 2: "Crown", 3: "Caries"}


class FakeDetector:
    """Stand-in model: returns fixed detections and records what it was given."""

    runtime = "fake-runtime 0.0"

    def __init__(self, dets: Detections | None = None):
        self.class_names = dict(CLASS_NAMES)
        self.dets = dets if dets is not None else default_detections()
        self.calls: list[tuple[int, ...]] = []

    def predict(self, bgr: np.ndarray, conf: float = config.CONF_FLOOR) -> Detections:
        self.calls.append(tuple(bgr.shape))
        return self.dets


def default_detections() -> Detections:
    return Detections(
        cls=np.array([3, 3, 3, 1, 0], dtype=np.int64),
        conf=np.array([0.71, 0.6246, 0.40, 0.44, 0.12], dtype=np.float32),
        xyxyn=np.array(
            [
                [0.41, 0.33, 0.52, 0.40],
                [0.10, 0.20, 0.15, 0.25],
                [0.60, 0.60, 0.70, 0.70],
                [0.30, 0.30, 0.35, 0.35],
                [0.80, 0.80, 0.90, 0.90],
            ],
            dtype=np.float32,
        ),
    )


def make_image_bytes(
    w: int = 64, h: int = 48, fmt: str = "JPEG", orientation: int | None = None, seed: int = 0
) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    im = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    kwargs = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kwargs["exif"] = exif.tobytes()
    if fmt == "JPEG":
        kwargs["quality"] = 95
    im.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


@pytest.fixture
def fake_detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def client_factory() -> Callable[..., TestClient]:
    clients: list[TestClient] = []

    def make(detector=None) -> TestClient:
        det = detector if detector is not None else FakeDetector()
        c = TestClient(create_app(lambda: det))
        c.__enter__()
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(client_factory) -> TestClient:
    return client_factory()


def weights_path_or_skip() -> str:
    path = os.environ.get("OC_WEIGHTS_PATH")
    if not path or not os.path.isfile(path):
        pytest.skip("OC_WEIGHTS_PATH not set: real-model tests skipped")
    return path


def sample_dir_or_skip() -> str:
    path = os.environ.get("OC_SAMPLE_DIR")
    if not path or not os.path.isdir(path):
        pytest.skip("OC_SAMPLE_DIR not set: sample-image tests skipped")
    return path
