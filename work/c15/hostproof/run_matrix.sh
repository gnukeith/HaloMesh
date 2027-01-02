#!/usr/bin/env bash
# Independent host proof for C15.
#
# Builds the pinned C14 test source and the patched C15 test source against CPU
# doubles (a fake hip/hip_runtime_api.h plus a host implementation of the two
# index entries and the tiled selector) and runs a fault matrix.
#
# No HIP toolchain, no GPU, no network, no service, one job, one core.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CORE="${HM_CORE:-2}"
MEM_KIB="${HM_MEM_KIB:-819200}"
ulimit -v "$MEM_KIB"
ulimit -f 16384

mkdir -p hostproof/bin
for v in c14 c15; do
    taskset -c "$CORE" g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra \
        -Iscratch/$v/include -Iscratch/$v/tests -Iscratch/$v/hip -Ihostproof/fake_hip \
        scratch/$v/tests/test_index_shared.cpp hostproof/cpu_double.cpp \
        -o hostproof/bin/test_index_shared_$v
done
echo "built hostproof/bin/test_index_shared_{c14,c15}"
echo

run() { # <binary> <mutation> <devices>
    set +e
    HM_MUTATION="$2" HM_FAKE_DEVICES="$3" \
        taskset -c "$CORE" "$1" >/dev/null 2>"$ROOT/hostproof/last.err"
    local rc=$?
    set -e
    if [ $rc -eq 0 ]; then echo "ACCEPT"; else echo "REJECT: $(head -1 "$ROOT/hostproof/last.err")"; fi
}

printf '%-20s | %-34s | %-52s\n' FAULT "C14 pinned candidate" "C15 patched"
echo "-----------------------------------------------------------------------------------------------------"
for m in none alias_peaks_row alias_select_first alias_select_short alias_select_ids \
         alias_clobber_row0 alias_guard tail reject_writes; do
    a="$(run "hostproof/bin/test_index_shared_c14" "$m" 1)"
    b="$(run "hostproof/bin/test_index_shared_c15" "$m" 1)"
    printf '%-20s | %-34s | %-52s\n' "$m" "$a" "$b"
done

echo
echo "fail-closed device requirement (HM_FAKE_DEVICES=0):"
for v in c14 c15; do
    set +e
    out="$(HM_FAKE_DEVICES=0 taskset -c "$CORE" "hostproof/bin/test_index_shared_$v" 2>&1 >/dev/null)"
    rc=$?
    set -e
    echo "  $v: exit=$rc  stderr=$out"
done
