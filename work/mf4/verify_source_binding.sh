#!/usr/bin/env bash
# mf4 companion check: source binding and patch safety. No Cargo, no network.
# Usage: bash work/mf4/verify_source_binding.sh
set -uo pipefail

W="$(cd "$(dirname "$0")" && pwd)"
CRATE="/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/control-plane"
PATCH_FILE="$W/f4_transcript_resume.patch"
ANCHORS="$W/source_anchors.txt"

pass=0
fail=0
note() { printf '%s\n' "$1"; }
ok() { pass=$((pass + 1)); note "PASS  $1"; }
bad() { fail=$((fail + 1)); note "FAIL  $1"; }

note "== 1. pinned input checksums =="
while IFS='|' read -r rel expected; do
  [ -z "$rel" ] && continue
  actual="$(sha256sum "$CRATE/$rel" | cut -d' ' -f1)"
  if [ "$actual" = "$expected" ]; then
    ok "checksum $rel"
  else
    bad "checksum $rel expected $expected got $actual"
  fi
done < "$W/pinned_inputs.txt"

note "== 2. patch shape =="
if [ -s "$PATCH_FILE" ]; then ok "patch present"; else bad "patch missing"; fi
files_touched="$(grep -c '^+++ ' "$PATCH_FILE")"
if [ "$files_touched" = "1" ]; then ok "patch touches exactly one file"; else bad "patch touches $files_touched files"; fi
if grep -q '^+++ b/src/http.rs' "$PATCH_FILE"; then ok "patch targets src/http.rs"; else bad "patch target is not src/http.rs"; fi
removed="$(grep -c '^-[^-]' "$PATCH_FILE")"
if [ "$removed" = "0" ]; then ok "patch only appends"; else bad "patch removes $removed lines"; fi

note "== 3. patch applies to a pristine copy =="
rm -rf "$W/scratch/apply"
mkdir -p "$W/scratch/apply/src"
cp "$CRATE/src/http.rs" "$W/scratch/apply/src/http.rs"
if (cd "$W/scratch/apply" && patch -p1 --dry-run --silent < "$PATCH_FILE"); then
  ok "patch -p1 --dry-run"
else
  bad "patch does not apply cleanly"
fi
if (cd "$W/scratch/apply" && patch -p1 --silent < "$PATCH_FILE"); then
  if tail -n 3 "$W/scratch/apply/src/http.rs" | grep -q '^}$'; then
    ok "patched file ends with a closing brace"
  else
    bad "patched file tail is unexpected"
  fi
else
  bad "patch application failed"
fi

note "== 4. source anchors the test binds to =="
while IFS='|' read -r rel line pattern; do
  [ -z "$rel" ] && continue
  got="$(sed -n "$line"p "$CRATE/$rel")"
  case "$got" in
    *"$pattern"*) ok "$rel:$line $pattern" ;;
    *) bad "$rel:$line expected to contain: $pattern (got: $got)" ;;
  esac
done < "$ANCHORS"

note "== 5. no fake approval, no guard bypass, no forbidden access =="
forbidden_pattern() {
  if grep -n -- "$1" "$PATCH_FILE" >/dev/null 2>&1; then
    bad "patch must not contain: $1"
  else
    ok "absent: $1"
  fi
}
forbidden_pattern "x-halomesh-armor-opt-out"
forbidden_pattern "parse_armor_opt_out"
forbidden_pattern "std::net"
forbidden_pattern "TcpListener"
forbidden_pattern "HALOMESH_TOKENIZER_PATH"
forbidden_pattern "hm_engine"
forbidden_pattern "std::process::Command"
forbidden_pattern "unsafe"

required_pattern() {
  if grep -n -- "$1" "$PATCH_FILE" >/dev/null 2>&1; then
    ok "present: $1"
  else
    bad "patch must contain: $1"
  fi
}
required_pattern "DecisionModelStub::denying()"
required_pattern "guard.allowed()"
required_pattern "permissive.consulted(),"
required_pattern "halomesh_core::armor_decision("
required_pattern "halomesh_core::armor_final_decision("
required_pattern "ArmorGateFailure::Denied"
required_pattern "ArmorGateFailure::AmbiguousHistory"
required_pattern "tool messages require tool_call_id"
required_pattern "acquire_for_key("
required_pattern "publish_checkpoint("
required_pattern "acquire_hit("
required_pattern "submit_async_with_prefix_hints("

note "== 6. artifact checksums =="
sha256sum "$PATCH_FILE" "$W/f4_module.rs" "$W/source_anchors.txt" "$W/pinned_inputs.txt" "$W/PLAN.md"

note "== summary =="
note "pass=$pass fail=$fail"
if [ "$fail" -eq 0 ]; then
  note "RESULT: OK"
  exit 0
fi
note "RESULT: FAILED"
exit 1
