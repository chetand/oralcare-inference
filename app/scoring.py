"""Turn raw detections into the per-photo result. Pure functions, no model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from . import config


@dataclass(frozen=True)
class Detections:
    """Post-NMS detections for one photo.

    cls:   (N,) integer class indices
    conf:  (N,) confidences in [0, 1]
    xyxyn: (N, 4) boxes as fractions of the (upright) image width and height
    """

    cls: np.ndarray
    conf: np.ndarray
    xyxyn: np.ndarray

    @staticmethod
    def empty() -> "Detections":
        return Detections(
            cls=np.zeros((0,), dtype=np.int64),
            conf=np.zeros((0,), dtype=np.float32),
            xyxyn=np.zeros((0, 4), dtype=np.float32),
        )


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, v))


def score_photo(
    dets: Detections,
    class_names: Mapping[int, str],
    threshold: float,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Score one photo.

    - score: highest Caries confidence, 0.0 when there is no Caries detection.
    - class_confidences: highest confidence for each model class, 0.0 if absent.
    - flagged: score >= threshold.
    - marked_areas: one box per Caries detection at or above the threshold,
      sorted by confidence (highest first); count == len(boxes).
    """
    cls = np.asarray(dets.cls).astype(np.int64).reshape(-1)
    conf = np.asarray(dets.conf, dtype=np.float64).reshape(-1)
    boxes = np.asarray(dets.xyxyn, dtype=np.float64).reshape(-1, 4)
    if not (len(cls) == len(conf) == len(boxes)):
        raise ValueError("detection arrays differ in length")

    class_confidences: dict[str, float] = {}
    for idx in sorted(class_names):
        name = class_names[idx]
        mask = cls == idx
        class_confidences[name] = float(conf[mask].max()) if mask.any() else 0.0

    scored_idx = [i for i, n in class_names.items() if n == config.SCORED_CLASS]
    if len(scored_idx) != 1:
        raise ValueError(f"class map must contain exactly one {config.SCORED_CLASS!r}")
    caries = cls == scored_idx[0]
    score = class_confidences[config.SCORED_CLASS]

    marked = caries & (conf >= threshold)
    order = np.argsort(-conf[marked], kind="stable")
    marked_boxes = boxes[marked][order]
    marked_conf = conf[marked][order]
    box_list = [
        {
            "x1": round(_clamp01(b[0]), 6),
            "y1": round(_clamp01(b[1]), 6),
            "x2": round(_clamp01(b[2]), 6),
            "y2": round(_clamp01(b[3]), 6),
            "confidence": float(c),
        }
        for b, c in zip(marked_boxes.tolist(), marked_conf.tolist())
    ]

    return {
        "width": int(width),
        "height": int(height),
        "score": score,
        "class_confidences": class_confidences,
        "flagged": bool(score >= threshold),
        "marked_areas": {"count": len(box_list), "boxes": box_list},
    }


def any_flagged(photos: Sequence[Mapping[str, Any] | None]) -> bool:
    return any(p is not None and p["flagged"] for p in photos)
