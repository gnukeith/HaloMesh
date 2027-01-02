#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

run_pinned() {
    (
        ulimit -v 1048576
        nice -n 19 ionice -c 3 taskset -c 9 "$@"
    )
}

# ASan reserves ~14 TiB of virtual address space for its shadow map before
# main, so RLIMIT_AS=1 GiB and RLIMIT_DATA=1 GiB make ASan abort at startup.
# Launch it as a transient user service with CPUAffinity=9, Nice=19,
# IOSchedulingClass=idle, MemoryMax=1G/swap off, and a 512 MiB ASan RSS
# watchdog. Otherwise fall back to direct CPU pin plus the RSS watchdog.
run_pinned_asan() {
    local asan_opts="hard_rss_limit_mb=512:detect_leaks=1:abort_on_error=1"
    if command -v systemd-run >/dev/null 2>&1; then
        if systemd-run --user --wait --pipe --quiet \
            -p CPUAffinity=9 -p Nice=19 -p IOSchedulingClass=idle \
            -p "WorkingDirectory=$PWD" -p MemoryMax=1G -p MemorySwapMax=0 \
            -- /usr/bin/env "ASAN_OPTIONS=$asan_opts" "$@"; then
            return 0
        fi
    fi
    ASAN_OPTIONS="$asan_opts" \
        nice -n 19 ionice -c 3 taskset -c 9 "$@"
}

BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/relu2_w2_v3_build.XXXXXX")"
trap 'rm -rf "$BUILD_DIR"' EXIT

COMMON_FLAGS=(
    -std=c++20
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Werror
    -ffp-contract=off
    -fno-fast-math
)

echo "== GCC host tests =="
run_pinned g++ "${COMMON_FLAGS[@]}" -O2 test_relu2_w2_v3.cpp -o "$BUILD_DIR/test_gcc"
run_pinned "$BUILD_DIR/test_gcc"

echo "== Clang host tests =="
run_pinned clang++ "${COMMON_FLAGS[@]}" -O2 test_relu2_w2_v3.cpp -o "$BUILD_DIR/test_clang"
run_pinned "$BUILD_DIR/test_clang"

echo "== Clang UBSan host tests (RLIMIT_AS 1 GiB) =="
run_pinned clang++ "${COMMON_FLAGS[@]}" -O1 -g -fno-omit-frame-pointer \
    -fsanitize=undefined -fno-sanitize-recover=all \
    test_relu2_w2_v3.cpp -o "$BUILD_DIR/test_ubsan"
run_pinned "$BUILD_DIR/test_ubsan"

echo "== Clang ASan/UBSan host tests (ASan needs transient service for VA) =="
run_pinned clang++ "${COMMON_FLAGS[@]}" -O1 -g -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-sanitize-recover=all \
    test_relu2_w2_v3.cpp -o "$BUILD_DIR/test_asan_ubsan"
run_pinned_asan "$BUILD_DIR/test_asan_ubsan"

echo "== Mock HIP syntax check: kernel host pass =="
run_pinned clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
    -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v3_gfx1151.hip

echo "== Mock HIP syntax check: kernel device-like pass =="
run_pinned clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ \
    -D__HIP_DEVICE_COMPILE__ -D__AMDGCN__ -D__AMDGCN_WAVEFRONT_SIZE__=32 \
    -Imock_hip -I. -Wall -Wextra -Wpedantic -Wshadow -Werror \
    relu2_w2_v3_gfx1151.hip

echo "== Mock HIP syntax check: bench host pass =="
run_pinned clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
    -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v3_bench.hip

echo "ALL_HOST_AND_MOCK_CHECKS_PASS"
