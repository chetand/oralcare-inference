import numpy as np
import pytest

from app import thresholds
from app.scoring import Detections, any_flagged, score_photo

from .conftest import CLASS_NAMES, default_detections

V1 = 0.6245


def test_score_is_highest_caries_confidence():
    r = score_photo(default_detections(), CLASS_NAMES, V1, 100, 80)
    assert r["score"] == pytest.approx(0.71, abs=1e-6)
    assert r["flagged"] is True


def test_class_confidences_cover_all_four_classes():
    r = score_photo(default_detections(), CLASS_NAMES, V1, 100, 80)
    assert set(r["class_confidences"]) == {"Abrasion", "Filling", "Crown", "Caries"}
    assert r["class_confidences"]["Crown"] == 0.0
    assert r["class_confidences"]["Filling"] == pytest.approx(0.44, abs=1e-6)
    assert r["class_confidences"]["Abrasion"] == pytest.approx(0.12, abs=1e-6)


def test_marked_areas_are_caries_at_or_above_threshold_sorted():
    r = score_photo(default_detections(), CLASS_NAMES, V1, 100, 80)
    boxes = r["marked_areas"]["boxes"]
    # 0.71 and 0.6246 (just above the threshold) count; 0.40 Caries and other classes do not.
    assert r["marked_areas"]["count"] == len(boxes) == 2
    assert [b["confidence"] for b in boxes] == sorted((b["confidence"] for b in boxes), reverse=True)
    assert boxes[0] == {
        "x1": pytest.approx(0.41, abs=1e-6),
        "y1": pytest.approx(0.33, abs=1e-6),
        "x2": pytest.approx(0.52, abs=1e-6),
        "y2": pytest.approx(0.40, abs=1e-6),
        "confidence": pytest.approx(0.71, abs=1e-6),
    }


def test_at_threshold_is_flagged_just_below_is_not():
    # float32 confidences, as the model returns them: the smallest float32 at or
    # above 0.6245 flags; the largest float32 below it does not.
    below = np.float32(V1)  # rounds to 0.62449998...
    assert float(below) < V1
    at = np.nextafter(below, np.float32(1))
    assert float(at) >= V1
    for c, expected in ((at, True), (below, False)):
        d = Detections(np.array([3]), np.array([c], np.float32), np.array([[0, 0, 1, 1]], np.float32))
        r = score_photo(d, CLASS_NAMES, V1, 10, 10)
        assert r["flagged"] is expected
        assert r["marked_areas"]["count"] == (1 if expected else 0)


def test_float32_threshold_value_is_compared_as_returned():
    # float32(0.6245) is slightly below the float64 0.6245; the comparison uses
    # the confidence exactly as the model returned it, as the trial did.
    assert float(np.float32(0.6245)) < 0.6245
    d = Detections(np.array([3]), np.array([0.6245], np.float32), np.array([[0, 0, 1, 1]], np.float32))
    r = score_photo(d, CLASS_NAMES, V1, 10, 10)
    assert r["flagged"] is False


def test_no_detections_scores_zero():
    r = score_photo(Detections.empty(), CLASS_NAMES, V1, 10, 10)
    assert r["score"] == 0.0
    assert r["flagged"] is False
    assert r["marked_areas"] == {"count": 0, "boxes": []}
    assert all(v == 0.0 for v in r["class_confidences"].values())


def test_caries_looked_up_by_name_not_index():
    names = {0: "Caries", 1: "Abrasion", 2: "Filling", 3: "Crown"}
    d = Detections(
        np.array([0, 3]), np.array([0.8, 0.9], np.float32), np.zeros((2, 4), np.float32)
    )
    r = score_photo(d, names, V1, 10, 10)
    assert r["score"] == pytest.approx(0.8, abs=1e-6)
    assert r["class_confidences"]["Crown"] == pytest.approx(0.9, abs=1e-6)


def test_missing_caries_class_is_refused():
    with pytest.raises(ValueError):
        score_photo(Detections.empty(), {0: "A", 1: "B"}, V1, 10, 10)


def test_boxes_are_clamped_to_unit_range():
    d = Detections(np.array([3]), np.array([0.9], np.float32), np.array([[-0.1, 0.2, 1.3, 0.5]], np.float32))
    b = score_photo(d, CLASS_NAMES, V1, 10, 10)["marked_areas"]["boxes"][0]
    assert (b["x1"], b["x2"]) == (0.0, 1.0)


def test_any_flagged_ignores_missing_photo():
    assert any_flagged([None, {"flagged": True}]) is True
    assert any_flagged([None, {"flagged": False}]) is False
    assert any_flagged([None, None]) is False


def test_threshold_table_v1():
    assert dict(thresholds.APPROVED_THRESHOLDS) == {"v1": 0.6245}
    assert thresholds.resolve("v1") == 0.6245
    with pytest.raises(thresholds.UnknownThresholdVersion):
        thresholds.resolve("0.5")
    with pytest.raises(TypeError):
        thresholds.APPROVED_THRESHOLDS["v2"] = 0.1  # read-only
