#!/usr/bin/env bash
# E04 host-only reproduction (CPU pinned, no HIP, no devices, no network).
#   1. preserved D65 suite against the E04 manifest (GCC default/strict,
#      Clang O1, Clang O2 ASan+UBSan default/strict), stdout compared with the
#      same suite against the untouched D65 manifest;
#   2. independent E04 red/green test: must fail on D65 and pass on E04;
#   3. optional head-only real header slices (--headers <dir>).
# Usage: ./repro_e04.sh [--headers <dir>]
set -euo pipefail
ulimit -c 0

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cpu=${CPU:-9}
build_timeout=${BUILD_TIMEOUT:-300}
run_timeout=${RUN_TIMEOUT:-180}

headers=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --headers)
            if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                echo "--headers requires a directory" >&2
                exit 2
            fi
            headers=$2
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done
if [ -n "$headers" ] && [ ! -d "$headers" ]; then
    echo "not a directory: $headers" >&2
    exit 2
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/e04-repro.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
cd "$here"

pin() { taskset -c "$cpu" nice -n 19 "$@"; }
base=(-std=c++20 -Wall -Wextra -Werror)
strict=(-ffp-contract=off -fno-fast-math)
san=(-fsanitize=address,undefined -fno-sanitize-recover=all)
run_san=(timeout "$run_timeout" env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1)

if [ -f SHA256SUMS ]; then
    sha256sum -c SHA256SUMS
fi

# --- 1. preserved suite: E04 manifest -------------------------------------
pin timeout "$build_timeout" g++ -O2 "${base[@]}" -Ikit-e04 \
    kit-e04/test_obl_gguf_mxfp4.cpp -o "$scratch/suite-gcc-default"
pin timeout "$run_timeout" "$scratch/suite-gcc-default" \
    >"$scratch/gcc-default.out" 2>"$scratch/gcc-default.err"
test ! -s "$scratch/gcc-default.err"

pin timeout "$build_timeout" g++ -O2 "${base[@]}" "${strict[@]}" -Ikit-e04 \
    kit-e04/test_obl_gguf_mxfp4.cpp -o "$scratch/suite-gcc-strict"
pin timeout "$run_timeout" "$scratch/suite-gcc-strict" \
    >"$scratch/gcc-strict.out" 2>"$scratch/gcc-strict.err"
test ! -s "$scratch/gcc-strict.err"
cmp "$scratch/gcc-default.out" "$scratch/gcc-strict.out"

pin timeout "$build_timeout" clang++ -O1 -g "${base[@]}" -Ikit-e04 \
    kit-e04/test_obl_gguf_mxfp4.cpp -o "$scratch/suite-clang-o1"
pin timeout "$run_timeout" "$scratch/suite-clang-o1" \
    >"$scratch/clang-o1.out" 2>"$scratch/clang-o1.err"
test ! -s "$scratch/clang-o1.err"
cmp "$scratch/gcc-strict.out" "$scratch/clang-o1.out"

pin timeout "$build_timeout" clang++ -O2 -g "${base[@]}" "${san[@]}" \
    -Ikit-e04 kit-e04/test_obl_gguf_mxfp4.cpp -o "$scratch/suite-clang-o2"
pin "${run_san[@]}" "$scratch/suite-clang-o2" >"$scratch/clang-o2.out" \
    2>"$scratch/clang-o2.err"
test ! -s "$scratch/clang-o2.err"
cmp "$scratch/gcc-strict.out" "$scratch/clang-o2.out"

pin timeout "$build_timeout" clang++ -O2 -g "${base[@]}" "${strict[@]}" \
    "${san[@]}" -fdenormal-fp-math=ieee -Ikit-e04 \
    kit-e04/test_obl_gguf_mxfp4.cpp -o "$scratch/suite-clang-o2-strict"
pin "${run_san[@]}" "$scratch/suite-clang-o2-strict" \
    >"$scratch/clang-o2-strict.out" 2>"$scratch/clang-o2-strict.err"
test ! -s "$scratch/clang-o2-strict.err"
cmp "$scratch/gcc-strict.out" "$scratch/clang-o2-strict.out"

# --- 1b. same suite against the untouched D65 manifest ---------------------
pin timeout "$build_timeout" g++ -O2 "${base[@]}" -Ikit-d65 \
    kit-d65/test_obl_gguf_mxfp4.cpp -o "$scratch/suite-d65"
pin timeout "$run_timeout" "$scratch/suite-d65" \
    >"$scratch/d65.out" 2>"$scratch/d65.err"
test ! -s "$scratch/d65.err"
cmp "$scratch/d65.out" "$scratch/gcc-strict.out"
echo "PRESERVED_SUITE_STDOUT_IDENTICAL d65=e04"

tail -2 "$scratch/gcc-strict.out"

# --- 2. independent red/green test ----------------------------------------
pin timeout "$build_timeout" g++ -O2 "${base[@]}" -Ikit-d65 \
    test_e04_handoff.cpp -o "$scratch/handoff-d65"
pin timeout "$build_timeout" g++ -O2 "${base[@]}" -Ikit-e04 \
    test_e04_handoff.cpp -o "$scratch/handoff-e04"

run_handoff() {
    local bin=$1 out=$2 err=$3
    shift 3
    pin timeout "$run_timeout" "$bin" "$@" >"$out" 2>"$err"
}

if [ -n "$headers" ]; then
    handoff_args=(--headers "$headers")
    expected_red=5
else
    handoff_args=()
    expected_red=3
fi

set +e
run_handoff "$scratch/handoff-d65" "$scratch/handoff-d65.out" \
    "$scratch/handoff-d65.err" "${handoff_args[@]}"
red_rc=$?
set -e
test "$red_rc" -eq 1
test "$(grep -c 'E04_FAIL' "$scratch/handoff-d65.err")" -eq "$expected_red"
test "$(grep -c 'admitted=1 want=reject' "$scratch/handoff-d65.out")" \
    -eq "$expected_red"
echo "RED_ON_D65 rc=$red_rc laundering_failures=$expected_red"

run_handoff "$scratch/handoff-e04" "$scratch/handoff-e04.out" \
    "$scratch/handoff-e04.err" "${handoff_args[@]}"
test ! -s "$scratch/handoff-e04.err"
cat "$scratch/handoff-e04.out"

# --- 3. head-only real header slices --------------------------------------
if [ -n "$headers" ]; then
    pin timeout "$run_timeout" "$scratch/suite-gcc-strict" \
        --verify-headers "$headers" >"$scratch/real-gcc.out" \
        2>"$scratch/real-gcc.err"
    test ! -s "$scratch/real-gcc.err"
    pin "${run_san[@]}" "$scratch/suite-clang-o2-strict" \
        --verify-headers "$headers" >"$scratch/real-clang.out" \
        2>"$scratch/real-clang.err"
    test ! -s "$scratch/real-clang.err"
    cmp "$scratch/real-gcc.out" "$scratch/real-clang.out"
    tail -2 "$scratch/real-gcc.out"
fi

echo "E04_REPRO_PASS"
