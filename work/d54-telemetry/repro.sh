#!/usr/bin/env bash
# D54 local reproduction: strict host tests, outage tests, sanitizer,
# JSON validator, patch apply + runtime syntax, and observer bench.
# Bounded by explicit timeouts; uses one CPU; removes all scratch on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CPU="${CPU:-14}"
REF_V8="${REF_V8:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8}"
BASE_TMP="${TMPDIR:-/tmp/halomesh}"
[ -d "$BASE_TMP" ] || BASE_TMP=/tmp
TMP="$(mktemp -d "$BASE_TMP/d54-repro.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

run1() {
    if command -v taskset >/dev/null 2>&1 && taskset -c "$CPU" true 2>/dev/null; then
        taskset -c "$CPU" "$@"
    else
        "$@"
    fi
}
bounded() {
    local secs="$1"; shift
    run1 timeout "${secs}s" "$@"
}

INC="$ROOT/overlay/kernels/runtime/src"
FLAGS=(-std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -I"$INC")
SAN_FLAGS=(-std=c++20 -O1 -g -Wall -Wextra -Werror -pthread
           -fsanitize=address,undefined -fno-omit-frame-pointer -I"$INC")

echo "== strict GCC host tests =="
run1 g++ "${FLAGS[@]}" "$ROOT/test_spec_telemetry.cpp" -o "$TMP/t_gcc"
bounded 20 "$TMP/t_gcc"

echo "== strict Clang host tests =="
run1 clang++ "${FLAGS[@]}" "$ROOT/test_spec_telemetry.cpp" -o "$TMP/t_clang"
bounded 20 "$TMP/t_clang"

echo "== Clang ASan+UBSan host tests =="
run1 clang++ "${SAN_FLAGS[@]}" "$ROOT/test_spec_telemetry.cpp" -o "$TMP/t_san"
ASAN_OPTIONS=detect_leaks=0 bounded 40 "$TMP/t_san"

echo "== GCC sanitizer attempt (optional: local libasan/libubsan may be absent) =="
if run1 g++ "${SAN_FLAGS[@]}" "$ROOT/test_spec_telemetry.cpp" -o "$TMP/t_gcc_san" \
        2>"$TMP/gcc-san.err"; then
    ASAN_OPTIONS=detect_leaks=0 bounded 40 "$TMP/t_gcc_san"
else
    echo "SKIP GCC sanitizer: $(tail -n 1 "$TMP/gcc-san.err")"
fi

echo "== JSON dump + strict validator self-test + validation =="
bounded 20 "$TMP/t_gcc" --dump-json >"$TMP/dump.jsonl" 2>"$TMP/test.log"
cat "$TMP/test.log"
python3 "$ROOT/validate_telemetry_json.py" --self-test
python3 "$ROOT/validate_telemetry_json.py" "$TMP/dump.jsonl"

echo "== observer/shutdown/large-aggregate bench =="
bounded 20 "$TMP/t_gcc" --bench >/dev/null 2>"$TMP/bench.log"
cat "$TMP/bench.log"

echo "== delta vs reference-v8 apply + strict runtime syntax =="
if [ -d "$REF_V8" ]; then
    cp -a "$REF_V8" "$TMP/ref"
    (cd "$TMP/ref" && patch -p1 --dry-run <"$ROOT/delta_vs_v8.patch" >/dev/null \
        && patch -p1 <"$ROOT/delta_vs_v8.patch" >/dev/null)
    for f in kernels/runtime/src/engine.cpp kernels/runtime/src/forward.cpp \
             kernels/runtime/src/runtime_internal.hpp kernels/runtime/src/spec_telemetry.hpp; do
        cmp "$TMP/ref/$f" "$ROOT/overlay/$f"
    done
    (cd "$ROOT" && sha256sum delta_vs_v8.patch)
    RINC=(-I"$TMP/ref/kernels/runtime/src" -I"$TMP/ref/kernels/runtime/include"
          -I"$TMP/ref/kernels/include" -I"$TMP/ref/kernels/transport/include"
          -I"$TMP/ref/kernels/hip")
    SYN=(-std=c++20 -D__HIP_PLATFORM_AMD__ -fsyntax-only -Wall -Wextra -Werror
         -Wno-unused-function -Wno-sign-compare -Wno-missing-field-initializers)
    for cxx in g++ clang++; do
        for unit in engine forward; do
            run1 "$cxx" "${SYN[@]}" "${RINC[@]}" \
                "$TMP/ref/kernels/runtime/src/$unit.cpp"
            echo "SYNTAX_OK $cxx $unit"
        done
    done
    echo "PATCH_APPLY_OK"
else
    echo "SKIP patch/syntax: reference-v8 not at $REF_V8 (set REF_V8)"
fi

echo "D54_REPRO_OK"
