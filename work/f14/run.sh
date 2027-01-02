#!/usr/bin/env bash
# F14 framing verification harness.
# usage: run.sh <tree_dir> <tag>
# Builds and runs every designated CPU suite against <tree_dir> (a telemetry-kernels
# tree), one job on CPU 8, bounded RAM/file sizes, no HIP/Cargo/network.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
TREE="$1"; TAG="$2"
OUT="$ROOT/out/$TAG"; GEN="$ROOT/gen/$TAG"
mkdir -p "$OUT" "$GEN"
cd "$ROOT"
ulimit -f 16384
ulimit -v 921600
CXX=(g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread)
CPU=8
rc_all=0

note() { printf '%s\n' "$*" | tee -a "$OUT/summary.txt"; }

build() { # <name> <src> [extra flags...]
  local name="$1"; shift
  local src="$1"; shift
  if "${CXX[@]}" "$@" "$src" -o "$OUT/$name" 2>"$OUT/$name.buildlog"; then
    note "BUILD ok   $name"
  else
    note "BUILD FAIL $name"; head -40 "$OUT/$name.buildlog" | tee -a "$OUT/summary.txt"; rc_all=1
  fi
  # -MM pinned dependency closure: proves which headers each suite compiles against.
  "${CXX[@]}" -MM "$@" "$src" > "$OUT/$name.deps" 2>/dev/null || true
}

run() { # <name> [args...]
  local name="$1"; shift
  [ -x "$OUT/$name" ] || { note "RUN skip   $name (no binary)"; return; }
  ( cd "$OUT" && taskset -c "$CPU" timeout 300 "./$name" "$@" > "$OUT/$name.stdout" 2>&1 )
  local rc=$?
  note "RUN $name exit=$rc :: $(tail -1 "$OUT/$name.stdout")"
  [ "$rc" -eq 0 ] || rc_all=1
}

note "=== tag=$TAG tree=$TREE ==="
note "header_sha256=$(sha256sum "$TREE/runtime/src/spec_telemetry.hpp" | cut -d' ' -f1)"

# 1. real original C++ CPU suites (pinned tree tests, unmodified)
build test_spec_telemetry "$TREE/runtime/tests/test_spec_telemetry.cpp" -I"$TREE/runtime/src"
build test_spec_telemetry_f10 "$TREE/runtime/tests/test_spec_telemetry_f10.cpp" -I"$TREE/runtime/src"

# 2. D90 review regression + frame validator
build review_regression "$CYC/frontier-review/review_regression.cpp" -I"$TREE/runtime/src"

# 3. F13 designated tests
build f13_adverse_framing "$CYC/f13/tests/f13_adverse_framing.cpp" -I"$TREE/runtime/src"
build long_mixed "$CYC/f13/long_mixed.cpp" -I"$TREE/runtime/src"
build long_run "$CYC/f13/long_run.cpp" -I"$TREE/runtime/src"

# 4. F13 real TokenSink slice test (verbatim production slices from this tree)
awk '/^struct TokenSink \{/,/^\};/' "$TREE/runtime/src/runtime_internal.hpp" > "$GEN/sink_decl.inc"
awk '/^void TokenSink::emit\(/,/^\}/' "$TREE/runtime/src/forward.cpp" > "$GEN/sink_emit.inc"
grep -q 'void emit' "$GEN/sink_decl.inc" || note "SLICE FAIL decl"
grep -q 's.finished = true' "$GEN/sink_emit.inc" || note "SLICE FAIL emit"
sha256sum "$GEN/sink_decl.inc" "$GEN/sink_emit.inc" >> "$OUT/slices.sha256"
build f13_sink_mixed_overflow "$CYC/f13/tests/f13_sink_mixed_overflow.cpp" \
  -I"$TREE/runtime/src" -I"$TREE/include" -I"$CYC/f12-repro/src" \
  -DF12_SINK_DECL_INC="\"$GEN/sink_decl.inc\"" -DF12_SINK_EMIT_INC="\"$GEN/sink_emit.inc\""

run test_spec_telemetry
run test_spec_telemetry_f10
run review_regression "$OUT/regression_frames.jsonl"
if [ -s "$OUT/regression_frames.jsonl" ]; then
  ( cd "$OUT" && python3 "$CYC/d90/validate_frames.py" "$OUT/regression_frames.jsonl" > "$OUT/validate_frames.log" 2>&1 )
  vrc=$?
  note "RUN validate_frames exit=$vrc :: $(tail -2 "$OUT/validate_frames.log" | tr '\n' ' ')"
  [ "$vrc" -eq 0 ] || rc_all=1
else
  note "RUN validate_frames skip (no frames)"; rc_all=1
fi
run f13_adverse_framing "$OUT/f13_adverse_frames.jsonl"
run f13_sink_mixed_overflow "$OUT/f13_sink_frames.jsonl"
run long_mixed
run long_run
note "=== tag=$TAG overall_rc=$rc_all ==="
exit "$rc_all"