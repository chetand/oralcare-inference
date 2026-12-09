"""Fixed service settings.

Everything here is part of the released service. Changing any value is a new
service version (bump SERVICE_VERSION), a new image, and a new source zip.
"""

from __future__ import annotations

import os

# Released service version. The README, the source-zip name and the git tag
# (v<SERVICE_VERSION>) all carry this value.
SERVICE_VERSION = "1.1.0"

# AlphaDent model (ZFTurbo/AlphaDent release v1.0).
MODEL_NAME = "AlphaDent YOLOv8x-seg 4-class"
WEIGHTS_FILENAME = "yolov8x_AlphaDent_4_classes_960px.pt"
WEIGHTS_VERSION = "v1.0"
WEIGHTS_MD5 = "aa62bd20dba8aa8818d0a666e77d7b25"
WEIGHTS_URL = (
    "https://github.com/ZFTurbo/AlphaDent/releases/download/v1.0/"
    "yolov8x_AlphaDent_4_classes_960px.pt"
)

# Inference settings, identical to the OC-3 offline trial so live scores are
# comparable with it: image size 960, NMS IoU 0.6, confidence floor 0.001.
IMGSZ = 960
IOU = 0.6
CONF_FLOOR = 0.001
MAX_DET = 300  # Ultralytics default, as in the trial.

# Letterbox: every photo is padded to a 960 x 960 square (Ultralytics
# rect=False), in full precision (FP32). The trial batched photos of mixed
# shapes, which Ultralytics pads to a square, so threshold v1 was calibrated on
# square-padded scores. Ultralytics' predict default (rect=True, minimal
# padding to 960 x 640) differs from the trial by up to 0.18 on low scores.
RECT = False
PADDING = "square"

# The scored class, looked up by name (never by index).
SCORED_CLASS = "Caries"
EXPECTED_CLASSES = ("Abrasion", "Filling", "Crown", "Caries")

# Request limits.
MAX_PHOTO_BYTES = 8 * 1024 * 1024  # 8 MiB per photo
MAX_PHOTO_PIXELS = 40_000_000  # 40 megapixels per photo
MAX_REQUEST_BYTES = 25 * 1024 * 1024  # three photos plus form overhead
MAX_TEXT_FIELD_CHARS = 128

# The three scored views (D94, D98). Left and right are dormant and must
# never be sent: they are refused as unexpected_field, like anything else.
PHOTO_FIELDS = ("front", "upper", "lower")
TEXT_FIELDS = ("threshold_version", "settings_version", "request_id")


def weights_path() -> str:
    return os.environ.get("OC_WEIGHTS_PATH", f"/opt/weights/{WEIGHTS_FILENAME}")


def torch_threads() -> int | None:
    value = os.environ.get("OC_TORCH_THREADS")
    return int(value) if value else None
