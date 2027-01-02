#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

tmp="$(mktemp -d ./.verify.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT

common=(-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror
        -ffp-contract=off -fno-fast-math -march=native)

# CPU 5 pin with a 1 GiB virtual-memory cap for compilers and native/UBSan runs.
pin_vm() {
    ( ulimit -v 1048576
      nice -n 19 ionice -c 3 taskset -c 5 "$@" )
}

# ASan reserves a huge virtual shadow mapping; keep the CPU/priority pin and
# drop only the virtual-address cap for the sanitizer binary itself.
pin_run() {
    ( nice -n 19 ionice -c 3 taskset -c 5 "$@" )
}

echo "== GCC 16 host build + run =="
pin_vm g++ -O2 "${common[@]}" test_bf16_relu2_w2_v2.cpp -o "$tmp/test_gcc"
pin_vm "$tmp/test_gcc" > "$tmp/gcc.log"

echo "== Clang 23 host build + run =="
pin_vm clang++ -O2 "${common[@]}" test_bf16_relu2_w2_v2.cpp -o "$tmp/test_clang"
pin_vm "$tmp/test_clang" > "$tmp/clang.log"

echo "== Clang 23 UBSan build + run =="
pin_vm clang++ -O1 -g "${common[@]}" -fsanitize=undefined \
    -fno-sanitize-recover=all test_bf16_relu2_w2_v2.cpp -o "$tmp/test_ubsan"
pin_vm "$tmp/test_ubsan" > "$tmp/ubsan.log"

echo "== Clang 23 ASan+UBSan build + run =="
pin_vm clang++ -O1 -g "${common[@]}" -fsanitize=address,undefined \
    -fno-sanitize-recover=all test_bf16_relu2_w2_v2.cpp -o "$tmp/test_asan"
pin_run env ASAN_OPTIONS=detect_leaks=1 "$tmp/test_asan" > "$tmp/asan.log"

for log in "$tmp/clang.log" "$tmp/ubsan.log" "$tmp/asan.log"; do
    if ! cmp -s "$tmp/gcc.log" "$log"; then
        echo "LOG_MISMATCH $log" >&2
        diff -u "$tmp/gcc.log" "$log" >&2 || true
        exit 1
    fi
done
echo "HOST_LOGS_MATCH gcc clang ubsan asan"
cat "$tmp/gcc.log"

mock_flags=(-x c++ -std=c++20 -fsyntax-only -Wall -Wextra -Wpedantic
            -Wshadow -Werror -Imock_hip -I.)

echo "== Mock HIP host-pass syntax check: gfx1151.hip =="
pin_vm clang++ "${mock_flags[@]}" -D__HIPCC__ bf16_relu2_w2_v2_gfx1151.hip

echo "== Mock HIP device-pass syntax check: gfx1151.hip =="
pin_vm clang++ "${mock_flags[@]}" -D__HIPCC__ -D__HIP_DEVICE_COMPILE__ \
    -D__gfx1151__ -D__AMDGCN_WAVEFRONT_SIZE__=32 bf16_relu2_w2_v2_gfx1151.hip

echo "== Mock HIP host-pass syntax check: bench.hip =="
pin_vm clang++ "${mock_flags[@]}" -D__HIPCC__ bf16_relu2_w2_v2_bench.hip

echo "VERIFY_PASS"
