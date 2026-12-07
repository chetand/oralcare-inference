#!/usr/bin/env bash
# Build the AGPL source zip for a released version and upload it to the public
# assets bucket (Cloudflare R2, served at https://assets.colaba.health).
#
#   scripts/publish-source-zip.sh <version>            build, check and upload
#   scripts/publish-source-zip.sh <version> --no-upload build and check only
#
# Needs: git, python3 (or python), and for upload: npx wrangler, logged in
# with `npx wrangler login` (or CLOUDFLARE_API_TOKEN set) with write access to
# the bucket, and R2_BUCKET_NAME set in the environment (never in this repo).
#
# The zip is `git archive` of the tag v<version>: exactly the committed source
# (with LICENSE, NOTICE and README), never local files such as weights or .env.
set -euo pipefail

VERSION="${1:?usage: publish-source-zip.sh <version> [--no-upload]}"
UPLOAD=1
[[ "${2:-}" == "--no-upload" ]] && UPLOAD=0
TAG="v${VERSION}"
PUBLIC_BASE="${PUBLIC_BASE:-https://assets.colaba.health}"
KEY_PREFIX="oralcare-inference/source"

cd "$(git rev-parse --show-toplevel)"
pick_python() {
  for c in python3 python py; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
      echo "$c"; return 0
    fi
  done
  echo "no working python found" >&2; return 1
}
PY="$(pick_python)"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "refusing: working tree is not clean" >&2; exit 1
fi
if ! git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
  echo "refusing: git tag ${TAG} does not exist (create it on the commit you deploy)" >&2; exit 1
fi

# Version and weights MD5 as committed at the tag.
CONFIG="$(git show "${TAG}:app/config.py")"
TAG_VERSION="$(sed -n 's/^SERVICE_VERSION = "\(.*\)"$/\1/p' <<<"$CONFIG")"
WEIGHTS_MD5="$(sed -n 's/^WEIGHTS_MD5 = "\([0-9a-f]\{32\}\)"$/\1/p' <<<"$CONFIG")"
if [[ "$TAG_VERSION" != "$VERSION" ]]; then
  echo "refusing: app/config.py at ${TAG} says SERVICE_VERSION=${TAG_VERSION}, not ${VERSION}" >&2; exit 1
fi
if [[ -z "$WEIGHTS_MD5" ]]; then
  echo "refusing: no WEIGHTS_MD5 in app/config.py at ${TAG}" >&2; exit 1
fi
README_AT_TAG="$(git show "${TAG}:README.md")"
if ! grep -q "$VERSION" <<<"$README_AT_TAG" || ! grep -q "$WEIGHTS_MD5" <<<"$README_AT_TAG"; then
  echo "refusing: README.md at ${TAG} must name version ${VERSION} and weights MD5 ${WEIGHTS_MD5}" >&2; exit 1
fi

NAME="oralcare-inference-${VERSION}-${WEIGHTS_MD5}"
mkdir -p dist
ZIP="dist/${NAME}.zip"
git archive --format=zip --prefix="${NAME}/" -o "$ZIP" "$TAG"

# Content checks: required files present; no weights, keys or secrets.
"$PY" - "$ZIP" "$NAME" <<'PYCHECK'
import re, sys, zipfile
zpath, prefix = sys.argv[1], sys.argv[2] + "/"
z = zipfile.ZipFile(zpath)
names = z.namelist()
for required in ("LICENSE", "NOTICE", "README.md", "Dockerfile", "requirements.txt", "app/main.py"):
    assert prefix + required in names, f"missing {required}"
banned_ext = (".pt", ".pth", ".onnx", ".safetensors", ".pem", ".key", ".p12", ".pfx")
banned_name = re.compile(r"(^|/)(\.env(\..*)?|credentials.*\.json|service-account.*\.json|.*-key\.json)$")
secret = re.compile(
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|\"private_key\"\s*:|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}"
    rb"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_\-]{35}|sk-[A-Za-z0-9]{32,}"
)
for n in names:
    low = n.lower()
    assert not low.endswith(banned_ext), f"banned file type: {n}"
    assert not banned_name.search(low), f"banned file name: {n}"
    if not n.endswith("/"):
        data = z.read(n)
        assert len(data) < 5_000_000, f"unexpectedly large file: {n}"
        m = secret.search(data)
        assert not m, f"possible secret in {n}"
print(f"zip check OK: {len(names)} entries")
PYCHECK

SHA256="$("$PY" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ZIP")"
KEY="${KEY_PREFIX}/${NAME}.zip"
URL="${PUBLIC_BASE}/${KEY}"
echo "zip:    $ZIP"
echo "sha256: $SHA256"
echo "key:    $KEY"
echo "url:    $URL"

if [[ "$UPLOAD" == 0 ]]; then
  echo "not uploaded (--no-upload)"; exit 0
fi

: "${R2_BUCKET_NAME:?set R2_BUCKET_NAME to the public assets bucket name}"
npx wrangler r2 object put "${R2_BUCKET_NAME}/${KEY}" \
  --file "$ZIP" \
  --content-type application/zip \
  --cache-control "public, max-age=31536000, immutable" \
  --remote

# The public link must work before the version goes live.
for i in 1 2 3 4 5 6; do
  if curl -fsSI "$URL" >/dev/null; then echo "public URL OK: $URL"; exit 0; fi
  sleep 5
done
echo "upload done but public URL did not return 200: $URL" >&2
exit 1
