#!/usr/bin/env bash
# Release one version: build the image, publish the source zip, deploy.
# The order means no version goes live without its source zip, and no zip is
# published for an image that failed to build.
#
#   R2_BUCKET_NAME=<bucket> scripts/release.sh 1.0.0
#
# Needs gcloud (logged in as a user with deploy rights on the project), npx
# wrangler (logged in), git, python3. Run from a clean checkout of tag v<version>.
set -euo pipefail

VERSION="${1:?usage: release.sh <version>}"
PROJECT="${PROJECT:-colaba-health-oralcare-infer01}"
REGION="asia-south1"
SERVICE="oralcare-inference"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/oralcare-inference/service:${VERSION}"
RUNTIME_SA="oralcare-inference-run@${PROJECT}.iam.gserviceaccount.com"

cd "$(git rev-parse --show-toplevel)"
[[ -z "$(git status --porcelain)" ]] || { echo "working tree not clean" >&2; exit 1; }
[[ "$(git rev-parse HEAD)" == "$(git rev-parse "v${VERSION}^{commit}")" ]] \
  || { echo "HEAD is not tag v${VERSION}" >&2; exit 1; }

echo "== 1/3 build image (Cloud Build, ${REGION}) =="
gcloud builds submit . \
  --project "$PROJECT" \
  --region "$REGION" \
  --tag "$IMAGE" \
  --timeout 1800s

echo "== 2/3 source zip =="
scripts/publish-source-zip.sh "$VERSION"

echo "== 3/3 deploy =="
gcloud run deploy "$SERVICE" \
  --project "$PROJECT" \
  --region "$REGION" \
  --image "$IMAGE" \
  --service-account "$RUNTIME_SA" \
  --no-allow-unauthenticated \
  --ingress all \
  --execution-environment gen2 \
  --min-instances 0 \
  --max-instances 2 \
  --cpu 4 \
  --memory 4Gi \
  --concurrency 1 \
  --timeout 120 \
  --cpu-boost \
  --cpu-throttling \
  --set-env-vars OC_TORCH_THREADS=4 \
  --labels "app=oralcare-inference,service-version=${VERSION//./-}"

gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --format 'value(status.url,status.latestReadyRevisionName)'
