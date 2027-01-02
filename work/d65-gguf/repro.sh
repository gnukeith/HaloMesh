#!/usr/bin/env bash
# Host-only D65 reproduction: bounded GCC default/strict, Clang O1 + O2
# ASan/UBSan/LSan, optional mock-HIP bench. CPU pinned.
# Usage: ./repro.sh [--verify-headers <dir>] [--mock-hip]
set -euo pipefail
ulimit -c 0

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cpu=${CPU:-10}
build_timeout=${BUILD_TIMEOUT:-180}
run_timeout=${RUN_TIMEOUT:-120}

usage() {
    echo "usage: $0 [--verify-headers <dir>] [--mock-hip]" >&2
}

verify_headers=""
mock_hip=0
if [ "${MOCK_HIP:-0}" = 1 ]; then
    mock_hip=1
fi
while [ "$#" -gt 0 ]; do
    case "$1" in
        --verify-headers)
            if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                echo "--verify-headers requires a directory" >&2
                usage
                exit 2
            fi
            if [ -n "$verify_headers" ]; then
                echo "duplicate --verify-headers" >&2
                usage
                exit 2
            fi
            verify_headers=$2
            shift 2
            ;;
        --mock-hip)
            mock_hip=1
            shift
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage
            exit 2
            ;;
    esac
done
if [ -n "$verify_headers" ] && [ ! -d "$verify_headers" ]; then
    echo "not a directory: $verify_headers" >&2
    exit 2
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/d65-gguf-repro.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
cd "$here"

pin() { taskset -c "$cpu" nice -n 19 "$@"; }
base=(-std=c++20 -Wall -Wextra -Werror)
strict=(-ffp-contract=off -fno-fast-math)
san=(-fsanitize=address,undefined -fno-sanitize-recover=all)
run_san=(timeout "$run_timeout" env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1)

if [ ! -f SHA256SUMS ]; then
    echo "missing SHA256SUMS in $here (incomplete overlay)" >&2
    exit 2
fi
sha256sum -c SHA256SUMS

pin timeout "$build_timeout" g++ -O2 "${base[@]}" -I. \
    test_obl_gguf_mxfp4.cpp -o "$scratch/test-gcc-default"
pin timeout "$run_timeout" "$scratch/test-gcc-default" \
    >"$scratch/gcc-default.out" 2>"$scratch/gcc-default.err"
test ! -s "$scratch/gcc-default.err"

pin timeout "$build_timeout" g++ -O2 "${base[@]}" "${strict[@]}" -I. \
    test_obl_gguf_mxfp4.cpp -o "$scratch/test-gcc-strict"
pin timeout "$run_timeout" "$scratch/test-gcc-strict" \
    >"$scratch/gcc-strict.out" 2>"$scratch/gcc-strict.err"
test ! -s "$scratch/gcc-strict.err"
cmp "$scratch/gcc-default.out" "$scratch/gcc-strict.out"

pin timeout "$build_timeout" clang++ -O1 -g "${base[@]}" -I. \
    test_obl_gguf_mxfp4.cpp -o "$scratch/test-clang-o1"
pin timeout "$run_timeout" "$scratch/test-clang-o1" \
    >"$scratch/clang-o1.out" 2>"$scratch/clang-o1.err"
test ! -s "$scratch/clang-o1.err"
cmp "$scratch/gcc-strict.out" "$scratch/clang-o1.out"

pin timeout "$build_timeout" clang++ -O2 -g "${base[@]}" "${san[@]}" -I. \
    test_obl_gguf_mxfp4.cpp -o "$scratch/test-clang-o2"
pin "${run_san[@]}" "$scratch/test-clang-o2" >"$scratch/clang-o2.out" \
    2>"$scratch/clang-o2.err"
test ! -s "$scratch/clang-o2.err"
cmp "$scratch/gcc-strict.out" "$scratch/clang-o2.out"

pin timeout "$build_timeout" clang++ -O2 -g "${base[@]}" "${strict[@]}" \
    "${san[@]}" -fdenormal-fp-math=ieee -I. test_obl_gguf_mxfp4.cpp \
    -o "$scratch/test-clang-o2-strict"
pin "${run_san[@]}" "$scratch/test-clang-o2-strict" \
    >"$scratch/clang-o2-strict.out" 2>"$scratch/clang-o2-strict.err"
test ! -s "$scratch/clang-o2-strict.err"
cmp "$scratch/gcc-strict.out" "$scratch/clang-o2-strict.out"

cat "$scratch/gcc-strict.out"

if [ -n "$verify_headers" ]; then
    pin timeout "$run_timeout" "$scratch/test-gcc-strict" \
        --verify-headers "$verify_headers" \
        >"$scratch/gcc-real.out" 2>"$scratch/gcc-real.err"
    test ! -s "$scratch/gcc-real.err"
    pin "${run_san[@]}" "$scratch/test-clang-o2-strict" \
        --verify-headers "$verify_headers" >"$scratch/clang-real.out" \
        2>"$scratch/clang-real.err"
    test ! -s "$scratch/clang-real.err"
    cmp "$scratch/gcc-real.out" "$scratch/clang-real.out"
    tail -2 "$scratch/gcc-real.out"
fi

if [ "$mock_hip" = 1 ]; then
    pin timeout "$build_timeout" clang++ -O2 "${base[@]}" "${strict[@]}" \
        -x c++ -I. -Imock_hip obl_gguf_mxfp4_bench.hip \
        -o "$scratch/bench-mock-clang"
    set +e
    pin timeout "$run_timeout" "$scratch/bench-mock-clang" \
        --reps 1 --warmup 0 --flush-mb 64 \
        >"$scratch/mock-clang.out" 2>"$scratch/mock-clang.err"
    rc=$?
    set -e
    test "$rc" -eq 1
    test ! -s "$scratch/mock-clang.err"
    test "$(wc -l <"$scratch/mock-clang.out")" -eq 44
    grep -q 'SIZE_BUDGET .*tracked_cur_b=0 cap_mib=240.000 leak_ok=1 sticky_err=0' \
        "$scratch/mock-clang.out"

    pin timeout "$build_timeout" g++ -O2 "${base[@]}" "${strict[@]}" \
        -Wno-comment -Wno-unknown-pragmas -x c++ -I. -Imock_hip \
        obl_gguf_mxfp4_bench.hip -o "$scratch/bench-mock-gcc"
    set +e
    pin timeout "$run_timeout" "$scratch/bench-mock-gcc" \
        --reps 1 --warmup 0 --flush-mb 64 \
        >"$scratch/mock-gcc.out" 2>"$scratch/mock-gcc.err"
    rc=$?
    set -e
    test "$rc" -eq 1
    test ! -s "$scratch/mock-gcc.err"
    cmp "$scratch/mock-clang.out" "$scratch/mock-gcc.out"
    tail -2 "$scratch/mock-clang.out"
fi

echo "REPRO_PASS"
