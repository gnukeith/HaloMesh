#!/usr/bin/env bash
# Reproduce D57 Rust scheduler tests against a private copy of reference-wave8.
# Usage: run_rust_tests.sh [green|red]
# Offline, one compiler job, CPU 11, local temp target checked < 900 MiB.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:-green}"
case "$MODE" in
  green|red) ;;
  *) echo "usage: $0 [green|red]" >&2; exit 2 ;;
esac
REF="${REFERENCE_WAVE8:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-wave8}"
CONTROL="$REF/control-plane"
FFI="$CONTROL/src/ffi.rs"
EXPECTED_FFI_SHA="f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b"
ACTUAL_FFI_SHA="$(sha256sum "$FFI" | awk '{print $1}')"
if [ "$ACTUAL_FFI_SHA" != "$EXPECTED_FFI_SHA" ]; then
  echo "ffi.rs SHA mismatch: $ACTUAL_FFI_SHA" >&2
  exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/hm-d57-rust.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

cp -a "$CONTROL" "$WORK/control-plane"
CRATE="$WORK/control-plane"

# Local Cargo home: only symlinks to the preinstalled read-only registry trees;
# mutable cache files stay inside the temp directory. No network, no global writes.
mkdir -p "$WORK/cargo-home/registry"
ln -s "${HOME:?}/.cargo/registry/cache" "$WORK/cargo-home/registry/cache"
ln -s "${HOME}/.cargo/registry/index" "$WORK/cargo-home/registry/index"
ln -s "${HOME}/.cargo/registry/src" "$WORK/cargo-home/registry/src"
TARGET="$WORK/target"

# Test-only read accessor for DecodeWindow private state (red test only).
if [ "$MODE" = "red" ]; then
  perl -0777 -i -pe 's/#\[derive\(Clone, Copy\)\]\npub\(crate\) struct MixedBudget/#[cfg(test)]\nimpl DecodeWindow {\n    pub(crate) fn test_state(\&self) -> (u64, usize) {\n        (self.step, self.times.len())\n    }\n}\n\n#[derive(Clone, Copy)]\npub(crate) struct MixedBudget/' "$CRATE/src/scheduler.rs"
fi

# Inject D57 tests inside the existing #[cfg(test)] mod tests at EOF of ffi.rs.
head -n -1 "$CRATE/src/ffi.rs" > "$WORK/ffi.head"
{
  cat "$WORK/ffi.head"
  cat "$HERE/rust/d57_tests.rs"
  if [ "$MODE" = "red" ]; then
    cat "$HERE/rust/d57_red_window_gap.rs"
  fi
  printf '\n}\n'
} > "$CRATE/src/ffi.rs"

FILTER="d57_"
if [ "$MODE" = "red" ]; then
  FILTER="d57_red_"
fi
LOG="$WORK/cargo-test.log"
set +e
taskset -c 11 env \
  CARGO_HOME="$WORK/cargo-home" \
  CARGO_TARGET_DIR="$TARGET" \
  CARGO_BUILD_JOBS=1 \
  CARGO_INCREMENTAL=0 \
  CARGO_PROFILE_DEV_DEBUG=0 \
  CARGO_PROFILE_TEST_DEBUG=0 \
  cargo test --manifest-path "$CRATE/Cargo.toml" --offline --locked --lib "$FILTER" -- --nocapture 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
set -e
TARGET_BYTES="$(du -sb "$TARGET" 2>/dev/null | awk '{print $1}')"
TARGET_BYTES="${TARGET_BYTES:-0}"
LIMIT=943718400
echo "D57 rust target bytes: $TARGET_BYTES (limit $LIMIT)"
if [ "$TARGET_BYTES" -ge "$LIMIT" ]; then
  echo "target budget exceeded" >&2
  exit 3
fi
if [ "$MODE" = "red" ]; then
  if [ "$rc" -eq 0 ]; then
    echo "RED test unexpectedly passed" >&2
    exit 4
  fi
  if ! grep -q "test ffi::tests::d57_red_pure_decode_window_is_not_recorded_after_mixed" "$LOG" \
     || ! grep -q "pure decode step did not record" "$LOG" \
     || ! grep -q "test result: FAILED. 0 passed; 1 failed" "$LOG"; then
    echo "RED test did not reach the expected assertion failure (compile/other error)" >&2
    exit 5
  fi
  echo "RED test failed as expected (exit $rc): pure decode window accounting gap reproduced."
  exit 0
fi
exit "$rc"
