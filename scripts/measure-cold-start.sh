#!/usr/bin/env bash
# Measure cold-start and warm latency of the deployed service, end to end.
#
#   scripts/measure-cold-start.sh <front.jpg> <upper.jpg> <lower.jpg> [cold_runs=5] [warm_runs=5] [mode=revision]
#
# mode=revision  each cold run first forces a fresh revision with no running
#                instance (an env-var bump), so the next request is a cold start.
#                Fast and repeatable; includes the new revision's image fetch.
# mode=idle      each cold run waits 20 minutes with no traffic so Cloud Run
#                scales to zero on its own (the real production case; slow).
#
# The caller needs roles/run.invoker (a project owner has it) and, for
# mode=revision, roles/run.developer. Writes cold-start-<UTC time>.csv and
# prints median and max per kind. Use test photos you are allowed to send
# (for example public dataset images), never a participant's photo.
set -euo pipefail

FRONT="${1:?front photo}"; UPPER="${2:?upper photo}"; LOWER="${3:?lower photo}"
COLD="${4:-5}"; WARM="${5:-5}"; MODE="${6:-revision}"
PROJECT="${PROJECT:-colaba-health-oralcare-infer01}"
REGION="asia-south1"; SERVICE="oralcare-inference"
pick_python() {
  for c in python3 python py; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
      echo "$c"; return 0
    fi
  done
  echo "no working python found" >&2; return 1
}
PY="$(pick_python)"

URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format 'value(status.url)')"
OUT="cold-start-$(date -u +%Y%m%dT%H%M%SZ).csv"
echo "kind,run,http_code,total_s,server_total_ms" > "$OUT"

call() {  # prints http_code,total_s,server_total_ms
  local token body code t
  token="$(gcloud auth print-identity-token)"
  body="$(mktemp)"
  read -r code t < <(curl -s -o "$body" -w '%{http_code} %{time_total}\n' \
    -H "Authorization: Bearer ${token}" \
    -F "front=@${FRONT};type=image/jpeg" -F "upper=@${UPPER};type=image/jpeg" -F "lower=@${LOWER};type=image/jpeg" \
    -F threshold_version=v1 -F settings_version=cold-start-probe -F request_id="probe-$RANDOM" \
    "${URL}/v1/analyze")
  local server_ms
  server_ms="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["timing_ms"]["total"])' "$body" 2>/dev/null || echo "")"
  rm -f "$body"
  echo "${code},${t},${server_ms}"
}

for i in $(seq 1 "$COLD"); do
  if [[ "$MODE" == "revision" ]]; then
    gcloud run services update "$SERVICE" --project "$PROJECT" --region "$REGION" \
      --update-env-vars "OC_COLD_PROBE=$(date +%s)" --quiet >/dev/null
  else
    echo "waiting 20 min for scale-to-zero (run $i/$COLD)..."; sleep 1200
  fi
  echo "cold,$i,$(call)" | tee -a "$OUT"
  for j in $(seq 1 "$WARM"); do
    echo "warm,$i.$j,$(call)" | tee -a "$OUT"
  done
done

"$PY" - "$OUT" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for kind in ("cold", "warm"):
    t = [float(r["total_s"]) for r in rows if r["kind"] == kind and r["http_code"] == "200"]
    bad = sum(1 for r in rows if r["kind"] == kind and r["http_code"] != "200")
    if t:
        print(f"{kind}: n={len(t)} median={statistics.median(t):.2f}s max={max(t):.2f}s non-200={bad}")
PY
echo "Startup stage timings (model_ready / service_ready log lines):"
echo "  gcloud logging read 'resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${SERVICE}\" AND jsonPayload.message=(\"model_ready\" OR \"service_ready\")' --project ${PROJECT} --limit 20 --format json"
echo "Results: $OUT"
