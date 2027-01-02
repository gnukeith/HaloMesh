#!/usr/bin/env bash
# D67 DecodeWindow regression runner.
# Usage: run_d67.sh [all|red|green]
# Offline, locked, one compiler job, CPU 5, disposable target < 750 MiB.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:-all}"
case "$MODE" in
  all|red|green) ;;
  *) echo "usage: $0 [all|red|green]" >&2; exit 2 ;;
esac
REF="${REFERENCE_WAVE8:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-wave8}"
CONTROL="$REF/control-plane"
FFI="$CONTROL/src/ffi.rs"
SCHED="$CONTROL/src/scheduler.rs"
EXPECTED_FFI_SHA="f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b"
EXPECTED_SCHED_SHA="7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9"
ACTUAL_FFI_SHA="$(sha256sum "$FFI" | awk '{print $1}')"
ACTUAL_SCHED_SHA="$(sha256sum "$SCHED" | awk '{print $1}')"
if [ "$ACTUAL_FFI_SHA" != "$EXPECTED_FFI_SHA" ] || [ "$ACTUAL_SCHED_SHA" != "$EXPECTED_SCHED_SHA" ]; then
  echo "reference-wave8 source SHA mismatch" >&2
  exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/hm-d67-rust.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

cp -a "$CONTROL" "$WORK/control-plane"
CRATE="$WORK/control-plane"

# Local Cargo home: symlinks to read-only registry trees, mutable state in temp.
mkdir -p "$WORK/cargo-home/registry"
ln -s "${HOME:?}/.cargo/registry/cache" "$WORK/cargo-home/registry/cache"
ln -s "${HOME}/.cargo/registry/index" "$WORK/cargo-home/registry/index"
ln -s "${HOME}/.cargo/registry/src" "$WORK/cargo-home/registry/src"
TARGET="$WORK/target"
LIMIT=786432000

# Test-only read accessors for DecodeWindow private state.
perl -0777 -i -pe 's/#\[derive\(Clone, Copy\)\]\npub\(crate\) struct MixedBudget/#[cfg(test)]\nimpl DecodeWindow {\n    pub(crate) fn test_step(\&self) -> u64 {\n        self.step\n    }\n\n    pub(crate) fn test_entries(\&self) -> usize {\n        self.times.len()\n    }\n}\n\n#[derive(Clone, Copy)]\npub(crate) struct MixedBudget/' "$CRATE/src/scheduler.rs"
grep -q "fn test_entries" "$CRATE/src/scheduler.rs"

inject_tests() {
  head -n -1 "$CRATE/src/ffi.rs" > "$WORK/ffi.head"
  {
    cat "$WORK/ffi.head"
    cat "$HERE/rust/d67_tests.rs"
    cat "$HERE/rust/d67_scenario.rs"
    printf '\n}\n'
  } > "$CRATE/src/ffi.rs"
}

run_filtered() {
  local filter="$1" log="$2"
  set +e
  taskset -c 5 env \
    CARGO_HOME="$WORK/cargo-home" \
    CARGO_TARGET_DIR="$TARGET" \
    CARGO_BUILD_JOBS=1 \
    CARGO_INCREMENTAL=0 \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_PROFILE_TEST_DEBUG=0 \
    cargo test --manifest-path "$CRATE/Cargo.toml" --offline --locked --lib "$filter" \
      -- --nocapture --test-threads=1 > "$log" 2>&1
  local rc=$?
  set -e
  return "$rc"
}

run_all_lib() {
  local log="$1"
  set +e
  taskset -c 5 env \
    CARGO_HOME="$WORK/cargo-home" \
    CARGO_TARGET_DIR="$TARGET" \
    CARGO_BUILD_JOBS=1 \
    CARGO_INCREMENTAL=0 \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_PROFILE_TEST_DEBUG=0 \
    cargo test --manifest-path "$CRATE/Cargo.toml" --offline --locked --lib \
      -- --test-threads=1 > "$log" 2>&1
  local rc=$?
  set -e
  return "$rc"
}

check_target() {
  local bytes
  bytes="$(du -sb "$TARGET" 2>/dev/null | awk '{print $1}')"
  bytes="${bytes:-0}"
  echo "D67 target bytes: $bytes (limit $LIMIT)"
  if [ "$bytes" -ge "$LIMIT" ]; then
    echo "target budget exceeded" >&2
    exit 3
  fi
}

inject_tests
if [ "$MODE" = "all" ] || [ "$MODE" = "red" ]; then
  BASE_RC=0
  run_filtered "d67_" "$WORK/baseline.log" || BASE_RC=$?
  check_target
  echo "=== BASELINE (unpatched) d67_ rc=$BASE_RC ==="
  grep -E '^test .*d67_|^test result:|^SCENARIO_' "$WORK/baseline.log" || true
  grep -E "pure decode step did not record|terminal step must not record|failed stage must not consume|panicked at|assertion .*failed" "$WORK/baseline.log" | head -30 || true
  if [ "$MODE" = "red" ]; then
    if [ "$BASE_RC" -eq 0 ]; then
      echo "expected baseline red failure, got green" >&2
      exit 4
    fi
    echo "RED baseline reproduced failures as expected."
    exit 0
  fi
  if [ "$BASE_RC" -eq 0 ]; then
    echo "expected baseline red failure, got green" >&2
    exit 4
  fi
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "green" ]; then
  patch -p1 -d "$CRATE" < "$HERE/d67_decode_window.patch"
  PATCH_RC=0
  run_filtered "d67_" "$WORK/patched.log" || PATCH_RC=$?
  check_target
  echo "=== PATCHED d67_ rc=$PATCH_RC ==="
  grep -E '^test .*d67_|^test result:|^SCENARIO_' "$WORK/patched.log" || true
  if [ "$PATCH_RC" -ne 0 ]; then
    grep -E "panicked at|assertion .*failed|error\[" "$WORK/patched.log" | head -40 || true
    exit "$PATCH_RC"
  fi

  ADAPT_RC=0
  run_filtered "adaptive_" "$WORK/adaptive.log" || ADAPT_RC=$?
  check_target
  echo "=== PATCHED existing adaptive_ rc=$ADAPT_RC ==="
  grep -E '^test result:' "$WORK/adaptive.log" || true
  if [ "$ADAPT_RC" -ne 0 ]; then
    grep -E "panicked at|assertion .*failed|FAILED|error\[" "$WORK/adaptive.log" | head -40 || true
    exit "$ADAPT_RC"
  fi

  ALL_RC=0
  run_all_lib "$WORK/all.log" || ALL_RC=$?
  check_target
  echo "=== PATCHED full lib rc=$ALL_RC ==="
  grep -E '^test result:' "$WORK/all.log" || true
  if [ "$ALL_RC" -ne 0 ]; then
    grep -E "^failures:|^    [a-z0-9_:]+|panicked at" "$WORK/all.log" | head -60 || true
  fi
  exit "$ALL_RC"
fi
