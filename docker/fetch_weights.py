"""Download the model weights at image build time and verify their MD5.

Usage: python fetch_weights.py <url> <expected_md5> <dest>
Exits non-zero (failing the build) on any download error or MD5 mismatch.
"""

import hashlib
import os
import sys
import urllib.request


def main() -> int:
    url, expected, dest = sys.argv[1], sys.argv[2].lower(), sys.argv[3]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    h = hashlib.md5()
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            h.update(chunk)
            f.write(chunk)
    actual = h.hexdigest()
    if actual != expected:
        os.remove(tmp)
        print(f"weights MD5 mismatch: got {actual}, expected {expected}", file=sys.stderr)
        return 1
    os.replace(tmp, dest)
    print(f"weights OK: {dest} md5={actual} bytes={os.path.getsize(dest)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
