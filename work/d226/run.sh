#!/usr/bin/env bash
# D226 reproducible run: verifies pinned inputs, builds strict C++20 host harness,
# runs full matrix/controls under exclusive lock 4/core 4, writes results.txt + analysis.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
Q=${Q:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1}
LOCK=${LOCK:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4}
CORE=${CORE:-4}
REPS=${1:-2}
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
ulimit -S -c 0 || true
fs_cur=$(ulimit -S -f)
if [ "$fs_cur" = "unlimited" ] || [ "$fs_cur" -gt 16384 ]; then
  ulimit -S -f 16384
fi
if [ "${HM_D226_LOCKED:-0}" != "1" ]; then
  exec flock -x "$LOCK" taskset -c "$CORE" env HM_D226_LOCKED=1 REPS="$REPS" bash "$0" "$@"
fi
# Pinned input binding (manifests + explicit input hashes; no pinned file is modified).
( cd "$Q/d201" && sha256sum -c --quiet manifest.sha256 )
( cd "$Q/d208" && sha256sum -c --quiet manifest.sha256 )
( cd "$Q/d189" && sha256sum -c --quiet manifest.sha256 )
( cd "$Q/e224" && sha256sum -c --quiet manifest.sha256 )
( cd "$Q/e-match" && sha256sum -c --quiet manifest.sha256 )
( cd "$Q/d187" && sha256sum -c --quiet manifest.sha256 )
( cd "$Q/d189" && sha256sum -c --quiet ../d189-hip.sha256 )
got=$(sha256sum "$Q/e224/manifest.sha256" | awk '{print $1}')
[ "$got" = "35009d2a8b5ccdbc1f2ae9b4fb7e918a5ec42570d0e3de00ff4ddd9473de50cb" ]
( cd "$Q" && sha256sum -c --quiet "$HERE/inputs.sha256" )
echo "pinned inputs: OK (e224 manifest $got)" >&2
TMP="$HERE/.run-tmp"; rm -rf "$TMP"; mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT
 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
     "$HERE/d226.cpp" -o "$TMP/d226"
 if [ "${CHECK_ONLY:-0}" = "1" ]; then
   "$TMP/d226" 1 smoke > "$TMP/smoke.log" 2>&1
   grep -E 'D208BIND_RESULT|MATRIX_SUMMARY' "$TMP/smoke.log"
   exit 0
 fi
 "$TMP/d226" "$REPS" > "$HERE/results.txt" 2>&1
python3 "$HERE/analyze.py" > "$HERE/analysis.txt"
grep -E 'D208BIND_RESULT|MATRIX_SUMMARY|CONTROL_SUMMARY' "$HERE/results.txt"
