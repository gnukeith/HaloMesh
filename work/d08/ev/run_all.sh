#!/bin/bash
# Reruns every piece of d08 evidence on one assigned core, one job at a time.
# Usage: ev/run_all.sh   (HM_CORE overrides the core, default 1)
set -u
cd "$(dirname "$0")/.."
CORE="${HM_CORE:-1}"
ulimit -f 16384   # 8 MiB per file at 512-byte blocks
ulimit -v 819200  # 800 MiB address space, one job at a time
status=0

run() {
    echo
    echo "=== $* ==="
    taskset -c "$CORE" "$@" || status=1
}

build() {
    taskset -c "$CORE" g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math \
        -ffp-contract=off "$@"
}

echo "host: $(g++ --version | head -1)"
echo "core: $CORE"

run python3 ev/arm_gate_check.py
run python3 ev/layout_plan.py
run python3 ev/dispatch_plan.py
run python3 ev/error_timing.py

for arm in 0 1; do
    echo
    echo "=== shipped test, arm $arm ==="
    if build -DHM_ENGRAM_OPERAND_ARM=$arm -o ev/arm$arm \
           b/runtime/tests/test_engram_operand_arm.cpp; then
        taskset -c "$CORE" ./ev/arm$arm || status=1
    else
        echo "FAIL arm $arm did not compile"
        status=1
    fi
done

echo
echo "=== shipped test, undefined arm ==="
if build -o ev/arm_none b/runtime/tests/test_engram_operand_arm.cpp \
       2>ev/arm_none.log; then
    echo "FAIL compiled without an explicit arm"
    status=1
else
    echo "PASS refused: $(head -1 ev/arm_none.log)"
fi

echo
if [ "$status" -eq 0 ]; then echo "ALL EVIDENCE PASSED"; else echo "EVIDENCE FAILED"; fi
exit "$status"
