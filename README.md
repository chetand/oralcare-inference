# oralcare-inference

OralCare Teeth Photos inference service: the server-side decay finding for the
Colaba Direct Health Teeth Photos experiment. It runs the AlphaDent model on the
front, upper and lower teeth photos and returns a score, the marked areas as
coordinates, and the versions used. It stores nothing. AGPL-3.0 (see `LICENSE`
and `NOTICE`). Not software for diagnosis.

## Deployed version

| | |
|---|---|
| Service version | **1.1.0** (git tag `v1.1.0`) |
| Model | AlphaDent YOLOv8x-seg, 4-class weights v1.0, `yolov8x_AlphaDent_4_classes_960px.pt` |
| Weights MD5 | **`aa62bd20dba8aa8818d0a666e77d7b25`** |
| Runtime | Ultralytics 8.4.225, torch 2.14.1+cpu, Python 3.13.16 |
| Inference settings | image size 960, NMS IoU 0.6, confidence floor 0.001, **square 960×960 padding** (Ultralytics `rect=False`), full precision (FP32) |
| Threshold versions | `v1` = 0.6245 |
| Source zip | `https://assets.colaba.health/oralcare-inference/source/oralcare-inference-1.1.0-aa62bd20dba8aa8818d0a666e77d7b25.zip` |

The Attributions page links this repository and the source zip of the deployed
version. Update this table in the same commit that changes the version.

## Threshold versions

The service holds its own list of approved threshold versions in
`app/thresholds.py`. It mirrors colaba.health's `oralcare_threshold_versions`.
The caller names a version (for example `v1`), and the service never accepts a
free number. **A new threshold version needs a new service release: add it to
`app/thresholds.py`, bump `SERVICE_VERSION` in `app/config.py`, update the table
above, tag, build, publish a new source zip and deploy.** Only then can
colaba.health's /admin offer that version. An unknown version returns 422.

**Threshold v1 was calibrated with square padding.** The OC-3 trial batched
photos of mixed shapes, and Ultralytics pads such a batch to 960×960 squares,
so the trial's scores (and v1 = 0.6245, set from them) are square-padded
scores. The service therefore pads every photo to a 960×960 square
(`rect=False`). Ultralytics' default for a single photo (`rect=True`, minimal
padding to 960×640) gave scores up to 0.18 away from the trial's. With square
padding, the six AlphaDent parity photos are within 0.0027 of the trial's
scores and no flag differs; the remaining difference is precision (the trial
ran FP16 on GPU, the service runs FP32 on CPU). A change of padding, image size
or precision changes scores and needs a new threshold calibration.

## API

Access is controlled by Google Cloud IAM. The service is deployed with
`--no-allow-unauthenticated`, and only the Worker's invoker service account can
call it. Every request carries `Authorization: Bearer <Google ID token>` with
the service URL as the audience. The service itself holds no secret.

### `POST /v1/analyze` (`multipart/form-data`)

| field | required | notes |
|---|---|---|
| `front` | one to three of `front`/`upper`/`lower` | JPEG or PNG (identified by content, not by declared type), at most 8 MiB and 40 megapixels |
| `upper` | one to three of `front`/`upper`/`lower` | same |
| `lower` | one to three of `front`/`upper`/`lower` | same |
| `threshold_version` | yes | an approved version, e.g. `v1`. Unknown → 422 |
| `settings_version` | yes | the /admin settings version the Worker read for this call (D54). Echoed back unchanged |
| `request_id` | no | echoed back and logged for correlation. Generated if absent |

- Send one, two or three of front, upper and lower; any subset is accepted. A
  photo not sent comes back as `null` (the partial-scan case).
- Any other field (for example a `left` or `right` photo) → 400
  `unexpected_field`. Only the front, upper and lower photos can be sent
  (D94, D98); the left and right views are dormant and must never be sent.
- Text fields: at most 128 printable characters. Whole request at most 25 MiB
  (three photos plus form overhead; enforced by the service, under Cloud Run's
  32 MB request limit).
- **EXIF orientation** is applied on the server, then all metadata is dropped.
  Coordinates are relative to the upright image, and `width`/`height` in the
  response are the upright size. An upright photo with no orientation tag is
  unchanged.

**200 response**

```json
{
  "request_id": "…",
  "service_version": "1.1.0",
  "model": {
    "name": "AlphaDent YOLOv8x-seg 4-class",
    "weights_version": "v1.0",
    "weights_md5": "aa62bd20dba8aa8818d0a666e77d7b25",
    "runtime": "ultralytics 8.4.225; torch 2.14.1+cpu; python 3.13.16",
    "imgsz": 960, "iou": 0.6, "conf_floor": 0.001,
    "padding": "square", "precision": "fp32"
  },
  "threshold": {"version": "v1", "value": 0.6245},
  "settings_version": "<as passed>",
  "photos": {
    "front": {
      "width": 3024, "height": 4032,
      "score": 0.44,
      "class_confidences": {"Abrasion": 0.10, "Filling": 0.44, "Crown": 0.0, "Caries": 0.44},
      "flagged": false,
      "marked_areas": {"count": 0, "boxes": []}
    },
    "upper": {
      "width": 3024, "height": 4032,
      "score": 0.71,
      "class_confidences": {"Abrasion": 0.12, "Filling": 0.44, "Crown": 0.0, "Caries": 0.71},
      "flagged": true,
      "marked_areas": {
        "count": 1,
        "boxes": [{"x1": 0.41, "y1": 0.33, "x2": 0.52, "y2": 0.40, "confidence": 0.71}]
      }
    },
    "lower": null
  },
  "flagged": true,
  "timing_ms": {"decode": 150, "inference": 2300, "total": 2500}
}
```

- `score`: the highest Caries confidence in the photo, or 0.0 if there is no
  Caries detection. It does not depend on the confidence floor (tested).
- `flagged`: `score >= threshold.value`. The top-level `flagged` is true if any
  **scored** photo is flagged.
- A photo that passed the type and size checks but could not be decoded comes
  back as `{"error": "undecodable_image"}` and nothing else in that object;
  the other photos score normally (D94). If **no** sent photo could be decoded,
  the whole call fails with 422 `undecodable_image`. A 200 therefore always
  means at least one photo was scored.
- A response in which any photo carries an error is **not a clear result** even
  when `flagged` is false: an unscored view was not checked. The caller
  (OC-13) must treat such a response accordingly.
- **Front photos are scored with the same rule and the same threshold v1 =
  0.6245 as upper and lower photos** (D94); there is no front-specific
  threshold. Known accuracy facts (from the OC-3 trial, not hidden): healthy
  front photos were flagged 12.1% of the time (about 5% on upper and lower),
  and **front sensitivity was never measured**.
- `class_confidences`: the highest confidence for each of the four classes, or
  0.0 if absent (D26).
- `marked_areas`: one box per Caries detection whose confidence is at or above
  the threshold, so `count` equals the number of boxes. Boxes are `x1,y1,x2,y2`
  fractions (0 to 1) of the upright width and height, highest confidence first.
- Confidences are compared exactly as the model returns them (32-bit floats), as
  in the trial.

**Errors**: JSON `{"error": "<code>", "detail": "…", "request_id": "…"}`.

| status | code |
|---|---|
| 400 | `missing_photo`, `missing_field`, `unexpected_field`, `duplicate_field`, `invalid_field`, `malformed_form` |
| 413 | `too_large` (photo over 8 MiB or 40 MP, request over 25 MiB) |
| 415 | `unsupported_type` (not multipart, or a photo that is not JPEG/PNG) |
| 422 | `unknown_threshold_version`, `undecodable_image` (per-photo in the 200 body when at least one photo scored; whole-call when no sent photo could be decoded) |
| 500 | `internal_error` |
| 503 | `model_not_ready` |

Through Cloud Run you may also see 401/403 (missing or wrong ID token) and
429/503 when both instances are busy. The caller treats every non-200 as
"this check could not run", never as a clear result.

### `GET /healthz`

200 with `service_version`, the `model` block and `threshold_versions` once the
model is loaded. The model loads, is MD5-checked and runs one warm-up inference
before the server accepts connections. A load failure stops the process, so a
broken revision never becomes ready.

## Privacy

- Photos exist only in request memory. Nothing is written to disk: the
  multipart body is parsed in memory (Starlette's own parser would spool large
  uploads to a temporary file), and nothing is cached or stored.
- Logs are JSON lines with request id, settings and threshold versions, byte
  sizes, image dimensions, timings, scores, counts and peak memory. The log
  function refuses bytes and long strings, and a test asserts that no image
  bytes, base64, hex or filename reach the logs. Uvicorn's access log is off.
- Ultralytics runs with `YOLO_OFFLINE=1` and settings `sync=False`, so it makes
  no network calls (no update checks, no usage analytics).

## Development and tests

```bash
py -3.13 -m venv .venv            # or python3.13 -m venv .venv
.venv/Scripts/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu torchvision==0.29.2+cpu
.venv/Scripts/python -m pip install --no-deps -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest                       # fast tests, stand-in model

# Real-model tests: weights (MD5-checked) and a folder of intraoral photos
OC_WEIGHTS_PATH=/path/to/yolov8x_AlphaDent_4_classes_960px.pt \
OC_SAMPLE_DIR=/path/to/photos \
.venv/Scripts/python -m pytest -m model -s           # writes test-reports/*.json
```

The real-model tests check that the in-memory decode gives the same score as
Ultralytics reading the file with square padding (the trial's path), that the
service runs square padding in FP32, that a photo scores the same alone and in
a batch of mixed shapes (how the trial ran), that the score does not depend on
the confidence floor, an end-to-end request, and the service's peak memory for
two worst-case photos (just under 40 MP each) in a fresh process.

Parity with the trial: `scripts/parity_check.py <trial_scores.csv> <image_dir>`
compares the service's scores with the trial's per-photo scores.

## Release and deploy

One-time setup (project owner):

```bash
P=colaba-health-oralcare-infer01
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project $P
# Runtime identity with no roles (the service calls no Google API)
gcloud iam service-accounts create oralcare-inference-run --project $P --display-name "oralcare-inference runtime"
# Identity the colaba.health Worker uses to call the service (OC-13)
gcloud iam service-accounts create oralcare-worker-invoker --project $P --display-name "colaba.health Worker invoker"
```

After the first deploy, allow only the Worker's identity to call the service:

```bash
gcloud run services add-iam-policy-binding oralcare-inference --project $P --region asia-south1 \
  --member serviceAccount:oralcare-worker-invoker@$P.iam.gserviceaccount.com --role roles/run.invoker
```

The Worker mints a Google ID token (audience = service URL) from that service
account's key, stored only as a Cloudflare secret (OC-13, #1266). The key is
never in this repository.

Each release, from a clean checkout of the tag:

```bash
git tag v1.0.0 && git push origin main v1.0.0
npx wrangler login                      # once per machine
R2_BUCKET_NAME=<public assets bucket> scripts/release.sh 1.0.0
```

`scripts/release.sh` runs, in order:

1. `gcloud builds submit` builds the image in asia-south1 into
   `asia-south1-docker.pkg.dev/colaba-health-oralcare-infer01/oralcare-inference/service:<version>`.
   The Dockerfile downloads the weights, checks the MD5, and loads the model once
   as a self-check. The build fails on any mismatch.
2. `scripts/publish-source-zip.sh <version>` builds
   `oralcare-inference-<version>-<weightsMD5>.zip` with `git archive` of the
   tag, checks it (LICENSE, NOTICE, README present; no weights, keys or
   secrets), uploads it to R2 under `oralcare-inference/source/`, and checks that
   the public URL returns 200.
3. `gcloud run deploy` deploys with the settings below.

Cloud Run settings: asia-south1, `--no-allow-unauthenticated`, min instances 0,
max instances 2, 4 vCPU, 4 GiB, **`--concurrency 1`** (at about 5 s per photo on
4 vCPU, two requests at once on one instance would roughly double each one's
time and add memory; there is no measurement for more, so keep 1), timeout
120 s, CPU boost on, CPU only during requests (`--cpu-throttling`), gen2.
Measured peak memory is about 1.6 GiB for two worst-case photos; photos are
processed one at a time, so three are expected to keep the same peak (not
measured for three). The caller (OC-13) must allow at least 60 s for a
three-photo call: warm inference is about 15 s (three times the per-photo
time; measured with the cold-start script), and cold start adds the model load.

Cold start: `scripts/measure-cold-start.sh <front.jpg> <upper.jpg> <lower.jpg>`
times 5 cold and 5 warm three-photo requests per cold run and prints median and
maximum.

## Licence

AGPL-3.0, see `LICENSE`. Model credits and third-party licences are in `NOTICE`.
