"""Compare the service's scores with the OC-3 trial's per-photo scores.

    OC_WEIGHTS_PATH=/path/to/yolov8x_AlphaDent_4_classes_960px.pt \
    python scripts/parity_check.py <trial_scores.csv> <image_dir> [--tolerance 0.01]

trial_scores.csv: header row with columns `filename` and `score` (the trial's
highest Caries confidence for that photo). Images are looked up by filename
in <image_dir>. Prints each photo, the largest absolute difference, and any
photo whose flag at v1 (0.6245) differs. Exit code 1 if the tolerance is
exceeded or a flag differs.

It scores through the service's own model wrapper, so it uses the service's
settings: image size 960, NMS 0.6, confidence floor 0.001, square 960 x 960
padding (rect=False), full precision. The trial ran in half precision on GPU
(torch 2.14.1+cu130) with photos batched in mixed shapes, which Ultralytics
also pads to squares; the service runs FP32 on CPU (torch 2.14.1+cpu). On the
six AlphaDent parity photos the largest difference was 0.0027 (FP16 vs FP32).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import config, thresholds  # noqa: E402
from app.imaging import decode_photo  # noqa: E402
from app.model import AlphaDentModel  # noqa: E402
from app.scoring import score_photo  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("image_dir")
    ap.add_argument("--tolerance", type=float, default=0.01)
    args = ap.parse_args()

    v1 = thresholds.resolve("v1")
    model = AlphaDentModel(config.weights_path())
    print(f"runtime: {model.runtime}; padding: {config.PADDING} (rect={config.RECT}); precision: fp32")
    worst = 0.0
    flag_diffs = []
    n = 0
    with open(args.csv, newline="") as f:
        for row in csv.DictReader(f):
            path = os.path.join(args.image_dir, row["filename"])
            trial = float(row["score"])
            with open(path, "rb") as img:
                photo = decode_photo("upper", img.read())
            ours = score_photo(
                model.predict(photo.bgr), model.class_names, v1, photo.width, photo.height
            )["score"]
            diff = abs(ours - trial)
            worst = max(worst, diff)
            n += 1
            if (ours >= v1) != (trial >= v1):
                flag_diffs.append(row["filename"])
            print(f"{row['filename']}\ttrial={trial:.6f}\tservice={ours:.6f}\tdiff={diff:.6f}")
    print(f"photos={n} max_abs_diff={worst:.6f} tolerance={args.tolerance} flag_differences={len(flag_diffs)}")
    for name in flag_diffs:
        print(f"FLAG DIFFERS: {name}")
    return 0 if worst <= args.tolerance and not flag_diffs else 1


if __name__ == "__main__":
    sys.exit(main())
