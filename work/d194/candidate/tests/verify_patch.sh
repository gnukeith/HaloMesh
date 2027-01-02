#!/usr/bin/env bash
# d194: prove the two patches are the incremental changes that produce v3 and v4.
#
#   1. original mf7 consumer_v3.patch patches pristine mf3 v2 to candidate v3
#      byte for byte (the input reader is preserved)
#   2. consumer_v4_delta.patch patches pristine v3 to candidate v4 byte for byte
#   3. negative control: the v4 delta must NOT apply to an unrelated reader
set -u
W="$(cd "$(dirname -- "$0")/.." && pwd)"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
P3="$W/patch/consumer_v3.patch"
P4="$W/patch/consumer_v4_delta.patch"
T="$W/out/patchcheck"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
umask 077
rc=0

rm -rf -- "$T"
mkdir -p "$T/v3/consumer" "$T/v4/consumer" "$T/neg/consumer"

echo "-- base identity"
B="$C/compare-v1/mf3/consumer/validate_frames_v2.py"
sha256sum "$B" "$W/consumer/validate_frames_v2.py" "$W/consumer/validate_frames_v3.py"

echo "-- 1. original mf7 patch: pristine mf3 base -> candidate v3"
cp "$B" "$T/v3/consumer/validate_frames_v2.py"
patch --dry-run --batch --fuzz=0 -p1 -d "$T/v3" < "$P3" || { echo "FAIL: v3 dry run"; rc=1; }
patch --batch --fuzz=0 -p1 -d "$T/v3" < "$P3" >/dev/null || { echo "FAIL: v3 apply"; rc=1; }
if cmp -s "$T/v3/consumer/validate_frames_v2.py" "$W/consumer/validate_frames_v3.py"; then
  echo "patched mf3 base is byte-identical to candidate validate_frames_v3.py"
else
  echo "FAIL: v3 patch result differs from candidate validate_frames_v3.py"
  rc=1
fi

echo "-- 2. d194 delta patch: pristine v3 -> candidate v4"
cp "$W/consumer/validate_frames_v3.py" "$T/v4/consumer/validate_frames_v3.py"
patch --dry-run --batch --fuzz=0 -p1 -d "$T/v4" < "$P4" || { echo "FAIL: v4 dry run"; rc=1; }
patch --batch --fuzz=0 -p1 -d "$T/v4" < "$P4" >/dev/null || { echo "FAIL: v4 apply"; rc=1; }
# patch applies to the existing old-name file in place (same as the mf7 v3 verify).
if cmp -s "$T/v4/consumer/validate_frames_v3.py" "$W/consumer/validate_frames_v4.py"; then
  echo "patched v3 is byte-identical to candidate validate_frames_v4.py"
  sha256sum "$T/v4/consumer/validate_frames_v3.py" "$W/consumer/validate_frames_v4.py"
else
  echo "FAIL: v4 patch result differs from candidate validate_frames_v4.py"
  diff -u "$T/v4/consumer/validate_frames_v3.py" "$W/consumer/validate_frames_v4.py" | head -40
  rc=1
fi

echo "-- 3. negative control: v4 delta must not apply to an unrelated reader"
cp "$C/d90/validate_frames.py" "$T/neg/consumer/validate_frames_v3.py"
if patch --dry-run --batch --fuzz=0 -p1 -d "$T/neg" < "$P4" >/dev/null 2>&1; then
  echo "FAIL: v4 delta applied to an unrelated reader"
  rc=1
else
  echo "unrelated reader rejected the v4 delta, as required"
fi

echo "-- patch stats"
echo "v3: bytes=$(wc -c < "$P3") hunks=$(grep -c '^@@' "$P3") +$(grep -c '^+' "$P3") -$(grep -c '^-' "$P3")"
echo "v4: bytes=$(wc -c < "$P4") hunks=$(grep -c '^@@' "$P4") +$(grep -c '^+' "$P4") -$(grep -c '^-' "$P4")"
echo "verify_patch_rc=$rc"
exit "$rc"
