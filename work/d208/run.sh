#!/usr/bin/env bash
# D208 reproduce: strict C++20 host replay + scheduler audit + price matrix.
# Self-locks limits/8 on core 8; verifies pinned inputs; writes results.txt.
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
Q=${Q:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1}
LOCK=${LOCK:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/8}
CORE=${CORE:-8}
if [ "${HM_D208_LOCKED:-0}" != "1" ]; then
  [ -e "$LOCK" ] || { echo "missing lock $LOCK" >&2; exit 2; }
  exec flock -x "$LOCK" taskset -c "$CORE" env HM_D208_LOCKED=1 bash "$0" "$@"
fi
ulimit -S -c 0 || true
fs_cur=$(ulimit -S -f)
if [ "$fs_cur" = "unlimited" ] || [ "$fs_cur" -gt 16384 ]; then
  ulimit -S -f 16384
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
TMP="$HERE/.run-tmp"
rm -rf "$TMP"; mkdir -p "$TMP"
export TMPDIR="$TMP"
trap 'rm -rf "$TMP"' EXIT

{
  echo "D208 reproduce: bash work/d208/run.sh (self-locks limits/8, taskset -c 8)"
  echo "Q=$Q"
  echo "compiler: $(g++ --version | head -1)"
  echo "=== pinned input check ==="
  (cd "$Q" && sha256sum -c --quiet "$HERE/inputs_used.sha256")
  (cd "$Q/d189" && sha256sum -c --quiet ../d189-hip.sha256)
  (cd "$Q/d187" && sha256sum -c --quiet manifest.sha256)
  echo "inputs_used: OK; d189-hip.sha256: OK; d187/manifest.sha256: OK"
  echo "=== strict build (-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror) ==="
  g++ -std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math \
      -Wall -Wextra -Werror -I"$Q/d187" -I"$Q/d189" \
      "$HERE/test_d208.cpp" -o "$TMP/test_d208"
  echo "compile warnings: 0"
  echo "=== run full matrix ==="
  rc=0
  /usr/bin/time -f 'TIME wall=%e user=%U rss_kb=%M' "$TMP/test_d208" || rc=$?
  echo "RUN_EXIT_CODE=$rc"
  [ "$rc" -eq 0 ]
} > results.txt 2>&1
echo "D208 PASS; results.txt written"
