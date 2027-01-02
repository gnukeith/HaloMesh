#!/usr/bin/env bash
# Host-only reproduction (GCC -Werror + Clang ASan/UBSan/LSan + mock-HIP bench).
# Usage: CPU=11 ./repro.sh [--verify-headers <dir>] [--mock-hip]
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cpu=${CPU:-11}
scratch=$(mktemp -d "${TMPDIR:-/tmp}/d43-gguf-v2-repro.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
cd "$here"

pin() { taskset -c "$cpu" nice -n 19 "$@"; }
common=(-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math)
san=(-fsanitize=address,undefined -fno-sanitize-recover=all -fdenormal-fp-math=ieee)

sha256sum -c SHA256SUMS

pin g++ -O2 "${common[@]}" -I. test_obl_gguf_mxfp4.cpp -o "$scratch/test-gcc"
pin "$scratch/test-gcc" >"$scratch/gcc.out" 2>"$scratch/gcc.err"
test ! -s "$scratch/gcc.err"

pin clang++ -O1 -g "${common[@]}" -I. test_obl_gguf_mxfp4.cpp \
    -o "$scratch/test-clang-o1"
pin clang++ -O2 -g "${common[@]}" "${san[@]}" -I. test_obl_gguf_mxfp4.cpp \
    -o "$scratch/test-clang-o2"
for b in test-clang-o1 test-clang-o2; do
    run=("$scratch/$b")
    if [ "$b" = test-clang-o2 ]; then
        run=(env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
            UBSAN_OPTIONS=halt_on_error=1 "$scratch/$b")
    fi
    pin "${run[@]}" >"$scratch/$b.out" 2>"$scratch/$b.err"
    test ! -s "$scratch/$b.err"
    cmp "$scratch/gcc.out" "$scratch/$b.out"
done
cat "$scratch/gcc.out"

if [ "${1:-}" = "--verify-headers" ] && [ -n "${2:-}" ]; then
    pin "$scratch/test-gcc" --verify-headers "$2" >"$scratch/gcc-real.out"
    pin env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
        UBSAN_OPTIONS=halt_on_error=1 \
        "$scratch/test-clang-o2" --verify-headers "$2" \
        >"$scratch/clang-real.out"
    cmp "$scratch/gcc-real.out" "$scratch/clang-real.out"
    tail -2 "$scratch/gcc-real.out"
fi

if [ "${MOCK_HIP:-0}" = 1 ] || [ "${2:-}" = "--mock-hip" ] ||
   [ "${3:-}" = "--mock-hip" ]; then
    pin clang++ -O2 "${common[@]}" -x c++ -I. -Imock_hip \
        obl_gguf_mxfp4_bench.hip -o "$scratch/bench-mock"
    set +e
    pin "$scratch/bench-mock" --reps 1 --warmup 0 --flush-mb 64 \
        >"$scratch/mock.out" 2>"$scratch/mock.err"
    rc=$?
    set -e
    test "$rc" -eq 1
    test ! -s "$scratch/mock.err"
    test "$(wc -l <"$scratch/mock.out")" -eq 44
    grep -q 'SIZE_BUDGET .*tracked_cur_b=0 cap_mib=240.000 leak_ok=1 sticky_err=0' \
        "$scratch/mock.out"
    tail -2 "$scratch/mock.out"
fi

echo "REPRO_PASS"
