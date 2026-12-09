"""Tests with the real AlphaDent weights.

Skipped unless OC_WEIGHTS_PATH points at the weights file (MD5-checked on
load). Tests that need real intraoral photos also need OC_SAMPLE_DIR (a folder
of .jpg/.png files; none are committed to this repository).
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.imaging import decode_photo
from app.main import create_app
from app.scoring import score_photo

from .conftest import sample_dir_or_skip, weights_path_or_skip

pytestmark = pytest.mark.model

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "test-reports")


@pytest.fixture(scope="module")
def model():
    path = weights_path_or_skip()
    from app.model import AlphaDentModel

    return AlphaDentModel(path)


@pytest.fixture(scope="module")
def samples() -> list[str]:
    d = sample_dir_or_skip()
    files = sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png")))
    if not files:
        pytest.skip("no images in OC_SAMPLE_DIR")
    return files


def caries_max(dets, names) -> float:
    idx = [i for i, n in names.items() if n == "Caries"][0]
    m = dets.cls == idx
    return float(dets.conf[m].max()) if m.any() else 0.0


def test_class_map_and_runtime(model):
    assert sorted(model.class_names.values()) == ["Abrasion", "Caries", "Crown", "Filling"]
    assert "ultralytics 8.4.225" in model.runtime
    assert "torch 2.14.1" in model.runtime


def test_wrong_md5_refuses_to_load():
    path = weights_path_or_skip()
    from app.model import AlphaDentModel, WeightsError

    with pytest.raises(WeightsError):
        AlphaDentModel(path, expected_md5="0" * 32)


def test_torch_threads_setting_survives_predict(monkeypatch):
    """Ultralytics resets torch's thread count on its first predict; the
    service keeps OC_TORCH_THREADS (set to the instance's vCPUs on Cloud Run)."""
    import torch

    path = weights_path_or_skip()
    from app.model import AlphaDentModel

    before = torch.get_num_threads()
    monkeypatch.setenv("OC_TORCH_THREADS", "2")
    try:
        m = AlphaDentModel(path)
        assert torch.get_num_threads() == 2
        m.predict(np.zeros((480, 640, 3), np.uint8))
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


def test_service_decode_matches_ultralytics_file_path(model, samples):
    """Our in-memory decode gives the same score as Ultralytics reading the
    file itself with square padding, which is how the OC-3 trial scored photos."""
    for path in samples:
        with open(path, "rb") as f:
            photo = decode_photo("upper", f.read())
        ours = caries_max(model.predict(photo.bgr), model.class_names)
        r = model._yolo.predict(
            path, imgsz=config.IMGSZ, iou=config.IOU, conf=config.CONF_FLOOR,
            max_det=config.MAX_DET, rect=False, device="cpu", verbose=False,
        )[0]
        names = {int(k): v for k, v in r.names.items()}
        idx = [i for i, n in names.items() if n == "Caries"][0]
        m = r.boxes.cls.cpu().numpy() == idx
        theirs = float(r.boxes.conf.cpu().numpy()[m].max()) if m.any() else 0.0
        assert ours == pytest.approx(theirs, abs=1e-6), path


def test_square_padding_in_fp32(model, samples):
    """The service pads to a 960 x 960 square and runs in full precision."""
    import torch

    with open(samples[0], "rb") as f:
        model.predict(decode_photo("upper", f.read()).bgr)
    predictor = model._yolo.predictor
    assert config.RECT is False and predictor.args.rect is False
    assert not predictor.model.backend.fp16
    assert next(predictor.model.backend.model.parameters()).dtype == torch.float32
    # Ultralytics' letterbox for one non-square photo under the service settings
    from ultralytics.data.augment import LetterBox

    lb = LetterBox(config.IMGSZ, auto=False, stride=predictor.model.stride)
    assert lb(image=np.zeros((3456, 5184, 3), np.uint8)).shape[:2] == (960, 960)
    assert predictor.pre_transform([np.zeros((3456, 5184, 3), np.uint8)])[0].shape[:2] == (960, 960)


def test_box_fractions_are_of_the_upright_original_image(model, samples):
    """D110/D111: the app stores, draws and exports these boxes, so the
    fractions must be of the upright original image (the echoed width/height),
    NOT of the padded 960x960 square the model actually sees."""
    threshold = 0.6245
    found = 0
    for path in samples:
        with open(path, "rb") as f:
            photo = decode_photo("front", f.read())
        if photo.width == photo.height:
            continue  # the test needs a non-square photo
        r = model._yolo.predict(
            photo.bgr, imgsz=config.IMGSZ, iou=config.IOU, conf=config.CONF_FLOOR,
            max_det=config.MAX_DET, rect=False, device="cpu", verbose=False,
        )[0]
        names = {int(k): v for k, v in r.names.items()}
        idx = [i for i, n in names.items() if n == "Caries"][0]
        conf = r.boxes.conf.cpu().numpy()
        keep = (r.boxes.cls.cpu().numpy() == idx) & (conf >= threshold)
        if not keep.any():
            continue
        # Ultralytics' own xyxy, in original-image (upright) pixels
        ref = r.boxes.xyxy.cpu().numpy()[keep]
        ours = score_photo(
            model.predict(photo.bgr), model.class_names, threshold, photo.width, photo.height
        )
        assert (ours["width"], ours["height"]) == (photo.width, photo.height), path
        assert ours["marked_areas"]["count"] == len(ref), path
        for box in ours["marked_areas"]["boxes"]:
            assert 0.0 <= box["x1"] < box["x2"] <= 1.0, (path, box)
            assert 0.0 <= box["y1"] < box["y2"] <= 1.0, (path, box)
            px = (
                box["x1"] * photo.width,
                box["y1"] * photo.height,
                box["x2"] * photo.width,
                box["y2"] * photo.height,
            )
            assert any(
                abs(px[0] - t[0]) <= 1
                and abs(px[1] - t[1]) <= 1
                and abs(px[2] - t[2]) <= 1
                and abs(px[3] - t[3]) <= 1
                for t in ref
            ), (path, px, ref.tolist())
        found += 1
    assert found >= 1, "no non-square sample produced a marked area to compare"


def test_same_score_alone_and_in_mixed_batch(model, samples):
    """A photo scores the same alone (the service) as in a batch of photos of
    mixed shapes (how the trial ran: Ultralytics pads such a batch to squares)."""
    photos = []
    for path in samples:
        with open(path, "rb") as f:
            photos.append(decode_photo("upper", f.read()).bgr)
    # guarantee mixed shapes: add a portrait crop of the first photo
    h, w = photos[0].shape[:2]
    photos.append(np.ascontiguousarray(photos[0][:, : w // 2]))
    assert len({p.shape for p in photos}) > 1

    alone = [caries_max(model.predict(p), model.class_names) for p in photos]
    results = model._yolo.predict(
        photos, batch=len(photos), imgsz=config.IMGSZ, iou=config.IOU, conf=config.CONF_FLOOR,
        max_det=config.MAX_DET, rect=True, device="cpu", verbose=False,
    )
    batched = []
    for r in results:
        idx = [i for i, n in r.names.items() if n == "Caries"][0]
        m = r.boxes.cls.cpu().numpy() == idx
        batched.append(float(r.boxes.conf.cpu().numpy()[m].max()) if m.any() else 0.0)
    # rect=True is Ultralytics' predict default; a mixed batch is still squared.
    assert batched == pytest.approx(alone, abs=1e-6)


def test_score_does_not_depend_on_confidence_floor(model, samples):
    for path in samples:
        with open(path, "rb") as f:
            bgr = decode_photo("upper", f.read()).bgr
        base = caries_max(model.predict(bgr, conf=0.001), model.class_names)
        for floor in (0.01, 0.1, 0.25):
            s = caries_max(model.predict(bgr, conf=floor), model.class_names)
            if base >= floor:
                assert s == pytest.approx(base, abs=1e-6), (path, floor)
            else:
                assert s == 0.0
            # flagged at v1 never changes for floors below 0.6245
            assert (s >= 0.6245) == (base >= 0.6245)


def test_end_to_end_real_model(model, samples, capfd):
    upper_path, lower_path = samples[0], samples[-1]
    upper, lower = open(upper_path, "rb").read(), open(lower_path, "rb").read()
    with TestClient(create_app(lambda: model)) as c:
        r = c.post(
            "/v1/analyze",
            data={"threshold_version": "v1", "settings_version": "t1", "request_id": "e2e"},
            files={"upper": ("zz-private-filename-7731.jpg", upper), "lower": ("l.jpg", lower)},
        )
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["model"]["runtime"] == model.runtime
    for name in ("upper", "lower"):
        p = b["photos"][name]
        assert 0.0 <= p["score"] <= 1.0
        assert p["flagged"] == (p["score"] >= 0.6245)
        assert p["marked_areas"]["count"] == len(p["marked_areas"]["boxes"])
        for box in p["marked_areas"]["boxes"]:
            assert 0 <= box["x1"] <= box["x2"] <= 1 and 0 <= box["y1"] <= box["y2"] <= 1
            assert box["confidence"] >= 0.6245
    # the same score as a direct call
    direct = score_photo(
        model.predict(decode_photo("upper", upper).bgr), model.class_names, 0.6245, 1, 1
    )["score"]
    assert b["photos"]["upper"]["score"] == pytest.approx(direct, abs=1e-9)

    from .test_no_image_in_logs import assert_clean

    out, err = capfd.readouterr()
    assert_clean((out + err).encode("utf-8", "surrogateescape"), upper)

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "sample-scores.json"), "w") as f:
        json.dump(
            {os.path.basename(p): b["photos"][n]["score"] for n, p in (("upper", upper_path), ("lower", lower_path))}
            | {"timing_ms": b["timing_ms"], "runtime": model.runtime},
            f,
            indent=2,
        )


def test_peak_memory_in_fresh_process(samples):
    """Peak memory of the whole service for normal and worst-case requests.
    Reported to test-reports/peak-memory.json. Fails if it exceeds 3.5 GiB,
    so a 4 GiB Cloud Run instance keeps headroom."""
    weights_path_or_skip()
    root = os.path.join(os.path.dirname(__file__), "..")
    proc = subprocess.run(
        [sys.executable, "-m", "tests.memory_probe", samples[0], samples[-1]],
        cwd=root, capture_output=True, text=True, timeout=900, env=os.environ.copy(),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = [l for l in proc.stdout.splitlines() if l.startswith("MEMORY_PROBE ")][-1]
    result = json.loads(line.split(" ", 1)[1])
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "peak-memory.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\npeak memory:", result)
    peak = result["after_worst_case_mb"]
    assert peak is not None
    assert peak < 3.5 * 1024, f"peak {peak} MiB is close to 4 GiB: deploy with 8Gi"
