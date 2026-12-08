import pytest

from app import config

from .conftest import FakeDetector, make_image_bytes

FORM = {"threshold_version": "v1", "settings_version": "s-42", "request_id": "req-1"}


def files(**photos):
    return {name: (f"{name}.jpg", data, "image/jpeg") for name, data in photos.items()}


def post(client, data=FORM, **photos):
    return client.post("/v1/analyze", data=data, files=files(**photos))


def test_healthz_reports_versions(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service_version"] == config.SERVICE_VERSION
    assert body["model"]["weights_md5"] == "aa62bd20dba8aa8818d0a666e77d7b25"
    assert body["threshold_versions"] == {"v1": 0.6245}


def test_analyze_full_response_contract(client):
    r = post(client, upper=make_image_bytes(64, 48), lower=make_image_bytes(80, 60, seed=1))
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["request_id"] == "req-1"
    assert b["service_version"] == config.SERVICE_VERSION
    assert b["model"] == {
        "name": "AlphaDent YOLOv8x-seg 4-class",
        "weights_version": "v1.0",
        "weights_md5": "aa62bd20dba8aa8818d0a666e77d7b25",
        "runtime": "fake-runtime 0.0",
        "imgsz": 960,
        "iou": 0.6,
        "conf_floor": 0.001,
        "padding": "square",
        "precision": "fp32",
    }
    assert b["threshold"] == {"version": "v1", "value": 0.6245}
    assert b["settings_version"] == "s-42"
    assert b["flagged"] is True
    assert set(b["timing_ms"]) == {"decode", "inference", "total"}
    up = b["photos"]["upper"]
    assert (up["width"], up["height"]) == (64, 48)
    assert b["photos"]["lower"]["width"] == 80
    assert set(up) == {"width", "height", "score", "class_confidences", "flagged", "marked_areas"}
    assert up["score"] == pytest.approx(0.71, abs=1e-6)
    assert up["marked_areas"]["count"] == len(up["marked_areas"]["boxes"]) == 2
    assert set(up["marked_areas"]["boxes"][0]) == {"x1", "y1", "x2", "y2", "confidence"}


def test_one_photo_is_allowed_and_other_is_null(client):
    r = post(client, lower=make_image_bytes())
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["photos"]["upper"] is None
    assert b["photos"]["lower"]["flagged"] is True
    assert b["flagged"] is True


def test_not_flagged_when_no_caries_above_threshold(client_factory):
    from app.scoring import Detections

    c = client_factory(FakeDetector(Detections.empty()))
    b = post(c, upper=make_image_bytes(), lower=make_image_bytes()).json()
    assert b["flagged"] is False
    assert b["photos"]["upper"]["score"] == 0.0


def test_request_id_generated_when_absent(client):
    data = {k: v for k, v in FORM.items() if k != "request_id"}
    b = post(client, data=data, upper=make_image_bytes()).json()
    assert len(b["request_id"]) == 32


def test_urlencoded_body_is_415(client):
    r = client.post("/v1/analyze", data=FORM)
    assert r.status_code == 415
    assert r.json()["error"] == "unsupported_type"


def test_unknown_text_field_refused(client):
    r = post(client, data={**FORM, "note": "hello"}, upper=make_image_bytes())
    assert r.status_code == 400
    assert r.json()["error"] == "unexpected_field"


def test_missing_photo_with_valid_form(client):
    # multipart with only text fields
    r = client.post(
        "/v1/analyze",
        files={k: (None, v) for k, v in FORM.items()},
    )
    assert r.status_code == 400
    assert r.json()["error"] == "missing_photo"


@pytest.mark.parametrize("missing", ["threshold_version", "settings_version"])
def test_required_text_fields(client, missing):
    data = {k: v for k, v in FORM.items() if k != missing}
    r = post(client, data=data, upper=make_image_bytes())
    assert r.status_code == 400
    assert r.json()["error"] == "missing_field"


@pytest.mark.parametrize("version", ["v2", "0.5", "0.6245", "V1"])
def test_unknown_threshold_version_is_422_and_model_not_called(client_factory, version):
    det = FakeDetector()
    c = client_factory(det)
    r = post(c, data={**FORM, "threshold_version": version}, upper=make_image_bytes())
    assert r.status_code == 422
    assert r.json()["error"] == "unknown_threshold_version"
    assert det.calls == []


@pytest.mark.parametrize("field", ["front", "left", "right", "image", "file"])
def test_other_photo_fields_refused(client_factory, field):
    det = FakeDetector()
    c = client_factory(det)
    r = c.post(
        "/v1/analyze",
        data=FORM,
        files={"upper": ("u.jpg", make_image_bytes(), "image/jpeg"), field: ("f.jpg", make_image_bytes(), "image/jpeg")},
    )
    assert r.status_code == 400
    assert r.json()["error"] == "unexpected_field"
    assert field not in r.text
    assert det.calls == []


def test_duplicate_photo_refused(client):
    r = client.post(
        "/v1/analyze",
        data=FORM,
        files=[("upper", ("a.jpg", make_image_bytes(), "image/jpeg")), ("upper", ("b.jpg", make_image_bytes(), "image/jpeg"))],
    )
    assert r.status_code == 400
    assert r.json()["error"] == "duplicate_field"


def test_photo_over_8mb_is_413(client):
    big = b"\xff\xd8\xff" + b"\0" * (config.MAX_PHOTO_BYTES + 1)
    r = post(client, upper=big)
    assert r.status_code == 413
    assert r.json()["error"] == "too_large"


def test_request_over_cap_is_413(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_REQUEST_BYTES", 1000)
    r = post(client, upper=make_image_bytes(200, 200))
    assert r.status_code == 413


def test_non_image_is_415(client):
    r = post(client, upper=b"%PDF-1.7 not an image")
    assert r.status_code == 415
    assert r.json()["error"] == "unsupported_type"


def test_undecodable_is_422(client):
    r = post(client, upper=make_image_bytes()[:30])
    assert r.status_code == 422


def test_long_settings_version_refused(client):
    r = post(client, data={**FORM, "settings_version": "x" * 200}, upper=make_image_bytes())
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_field"


def test_model_error_is_500_without_internals(client_factory):
    class Boom(FakeDetector):
        def predict(self, bgr, conf=config.CONF_FLOOR):
            raise RuntimeError("secret internal path /opt/x")

    c = client_factory(Boom())
    r = post(c, upper=make_image_bytes())
    assert r.status_code == 500
    assert r.json()["error"] == "internal_error"
    assert "/opt/x" not in r.text


def test_model_receives_upright_bgr(client_factory):
    det = FakeDetector()
    c = client_factory(det)
    post(c, upper=make_image_bytes(64, 48, orientation=6))
    assert det.calls == [(64, 48, 3)]


def test_docs_endpoints_disabled(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
