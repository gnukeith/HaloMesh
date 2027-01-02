#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
ROOT=/tmp/hm-delivery-study.CoKUaGGX/review
Q=$ROOT/cycle/compare-v1
Y20=$ROOT/cycle/pinned/y20
V=$ROOT/reference-v8/kernels
W=$ROOT/reference-wave8/kernels
H=$ROOT/reference-v8/control-plane
G=$ROOT/reference-wave8/control-plane
LOCK=$ROOT/cycle/limits/5
ulimit -c 0 -f 16384 -v 665600
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE" LC_ALL=C

verify_inputs() {
  (cd "$Y20" && sha256sum -c --quiet manifest.sha256)
  (cd "$Q/d220" && sha256sum -c --quiet manifest.sha256 && sha256sum -c --quiet supplement.sha256)
  (cd "$Q/p7" && sha256sum -c --quiet manifest.sha256)
  (cd "$Q/agreement" && sha256sum -c --quiet manifest.sha256)
  (cd "$ROOT" && sha256sum -c --quiet "$HERE/inputs.sha256")
}
verify_inputs

B=$(mktemp -d "$HERE/.build.XXXXXX")
trap 'rm -rf "$B"' EXIT

flock -x "$LOCK" taskset -c 5 python3 -B "$HERE/extract.py" \
  --y20 "$Y20" --v "$V" --w "$W" --h "$H" --g "$G" --out "$B" > "$B/extract.log"

flock -x "$LOCK" taskset -c 5 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  -fno-fast-math -ffp-contract=off \
  -I "$B" -I "$Y20/candidate/runtime/src" -I "$Y20/candidate/runtime/include" \
  -I "$Y20/candidate/include" -I "$Y20/candidate/transport/include" \
  "$HERE/d247.cpp" -o "$B/d247"

flock -x "$LOCK" taskset -c 5 timeout 60s "$B/d247" > "$HERE/results.txt"
verify_inputs
sha256sum "$HERE/results.txt"
