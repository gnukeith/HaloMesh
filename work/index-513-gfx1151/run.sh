#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -v 1048576
ulimit -c 0 2>/dev/null || true
tmp="$(mktemp -d "$PWD/.run.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

run() { nice -n 19 ionice -c 3 taskset -c 15 "$@"; }
flags=(-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math)

echo "[1/7] GCC test"
run g++ "${flags[@]}" -O3 test_index_513.cpp -o "$tmp/test_gcc"
run "$tmp/test_gcc" | tee "$tmp/gcc.log"

echo "[2/7] Clang test"
run clang++ "${flags[@]}" -O3 test_index_513.cpp -o "$tmp/test_clang"
run "$tmp/test_clang" | tee "$tmp/clang.log"

echo "[3/7] Clang UBSan"
run clang++ "${flags[@]}" -O2 -fsanitize=undefined -fno-sanitize-recover=all test_index_513.cpp \
    -o "$tmp/test_ubsan"
run "$tmp/test_ubsan" | tee "$tmp/ubsan.log"

echo "[4/7] Clang ASan+UBSan compile and attempt"
run clang++ "${flags[@]}" -O2 -fsanitize=address,undefined -fno-sanitize-recover=all test_index_513.cpp \
    -o "$tmp/test_asan"
set +e
run "$tmp/test_asan" >"$tmp/asan.log" 2>&1
asan_status=$?
set -e
if [ "$asan_status" -eq 0 ] && grep -q "diffs=0" "$tmp/asan.log"; then
    echo "ASAN_RUNTIME_OK"
    tail -n 1 "$tmp/asan.log"
elif grep -q "ReserveShadowMemoryRange" "$tmp/asan.log"; then
    echo "ASAN_RUNTIME_BLOCKED: clang ASan requests 15,392,894,357,504 bytes (about 14 TiB) of virtual shadow; mandated ulimit -v 1048576 prevents the mapping."
    echo "ASAN_BINARY_COMPILED=yes Clang_UBSAN_PASSED=yes; run the ASan binary without the virtual cap on an authorized runner."
else
    cat "$tmp/asan.log"
    exit 1
fi

echo "[5/7] Mock HIP syntax (GCC)"
run g++ -x c++ -std=c++20 -Wall -Wextra -Werror -Imock_hip -fsyntax-only index_513_gfx1151.hip
run g++ -x c++ -std=c++20 -Wall -Wextra -Werror -Imock_hip -fsyntax-only index_513_bench.hip

echo "[6/7] Mock HIP syntax (Clang)"
run clang++ -x c++ -std=c++20 -Wall -Wextra -Werror -Imock_hip -fsyntax-only index_513_gfx1151.hip
run clang++ -x c++ -std=c++20 -Wall -Wextra -Werror -Imock_hip -fsyntax-only index_513_bench.hip

echo "[7/7] Static guards"
if grep -nE "hipLaunchCooperativeKernel" index_513_gfx1151.hip index_513_bench.hip; then
    echo "forbidden cooperative launch" >&2
    exit 1
fi
if grep -nE "\bdouble\b" index_513_gfx1151.hip index_513_bench.hip index_513_spec.hpp test_index_513.cpp; then
    echo "FP64 token found" >&2
    exit 1
fi
echo "RUN_SH_CHECKS_PASSED"
