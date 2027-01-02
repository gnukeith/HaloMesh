#!/bin/bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
C="$HERE/candidate"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2
ulimit -c 0 || exit 1
if ! ulimit -f 16384 2>/dev/null; then
    f=$(ulimit -Sf)
    case "$f" in ''|*[!0-9]*) echo "cannot cap file size"; exit 1 ;; esac
    [ "$f" -le 16384 ] || { echo "file size cap looser than 16384"; exit 1; }
fi
if ! ulimit -v 450560 2>/dev/null; then
    v=$(ulimit -Sv)
    case "$v" in ''|*[!0-9]*) echo "cannot cap virtual memory"; exit 1 ;; esac
    [ "$v" -le 450560 ] || { echo "virtual memory cap looser than 450560"; exit 1; }
fi
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
cd "$HERE" || exit 1

CXXFLAGS=(-std=c++20 -O2 -DNDEBUG -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Werror
          -fno-fast-math -ffp-contract=off
          -I"$C/runtime/include" -I"$C/runtime/src" -I"$C/include"
          -I"$C/transport/include" -I"$C/hip")

rm -f "$HERE/fault_fixture"
flock -x "$LOCK" taskset -c 2 g++ "${CXXFLAGS[@]}" fault_fixture.cpp -o fault_fixture
rc=$?
echo "positive_compile_rc=$rc"
[ "$rc" -eq 0 ] || exit 1

flock -x "$LOCK" taskset -c 2 ./fault_fixture
rc=$?
echo "positive_run_rc=$rc"
[ "$rc" -eq 0 ] || exit 1

# Negative control: remove the remap status check in a scratch copy of the
# patched header. The fixture must fail because a stale consumer is launched.
d=$(mktemp -d "$HERE/.neg.XXXXXX")
trap 'rm -rf -- "$d"' EXIT
cp -a "$C" "$d/candidate"
h="$d/candidate/runtime/src/runtime_internal.hpp"
perl -0pi -e 's/(topk_pos \+ size_t\(base \+ r0 \+ off\) \* kIndexTopK, map, idx_hi\);\n\s*)if \(st != HM_ENGINE_OK\) return st;/${1}(void)st;/' "$h"
if ! grep -q '(void)st;' "$h"; then
    echo "negative control mutation failed to apply"
    exit 1
fi
NC="$d/candidate"
NCFLAGS=(-std=c++20 -O2 -DNDEBUG -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Werror
         -fno-fast-math -ffp-contract=off
         -I"$NC/runtime/include" -I"$NC/runtime/src" -I"$NC/include"
         -I"$NC/transport/include" -I"$NC/hip")
flock -x "$LOCK" taskset -c 2 g++ "${NCFLAGS[@]}" fault_fixture.cpp \
    -o "$d/fault_fixture_mutant"
rc=$?
echo "negative_compile_rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "negative control compile failed"
    exit 1
fi
flock -x "$LOCK" taskset -c 2 "$d/fault_fixture_mutant" > "$d/negative.log" 2>&1
nrc=$?
cat "$d/negative.log"
echo "negative_run_rc=$nrc (expected nonzero)"
if [ "$nrc" -eq 0 ]; then
    echo "negative control failed: mutant passed"
    exit 1
fi
if ! grep -q 'FAIL' "$d/negative.log"; then
    echo "negative control failed: no fixture failure line"
    exit 1
fi
echo "NEGATIVE_CONTROL_CAUGHT"
exit 0
