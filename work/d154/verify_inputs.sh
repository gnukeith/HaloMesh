#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/mc6
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2
ulimit -c 0 -f 16384
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1
{
  echo "== hashes =="
  sha256sum "$P/candidate.patch" "$P/manifest.sha256"
  echo "== manifest check =="
  (cd "$P" && sha256sum -c manifest.sha256 > "$HERE/manifest_check.log")
  echo "manifest_entries=$(wc -l < "$P/manifest.sha256") ok=$(grep -c ': OK$' "$HERE/manifest_check.log")"
  echo "== replay forward =="
  cd "$HERE/replay"
  rm -rf forward reverse
  cp -a "$P/base" forward
  (cd forward && patch -p1 --no-backup-if-mismatch < "$P/candidate.patch" > "$HERE/apply_forward.log")
  diff -ruN forward "$P/candidate" > cmp_forward_to_candidate.diff
  echo "replay_apply_files=$(grep -c '^patching file' "$HERE/apply_forward.log") diff_bytes=$(wc -c < cmp_forward_to_candidate.diff)"
  echo "== replay reverse =="
  cp -a "$P/candidate" reverse
  (cd reverse && patch -p1 -R --no-backup-if-mismatch < "$P/candidate.patch" > "$HERE/apply_reverse.log")
  diff -ruN reverse "$P/base" > cmp_reverse_to_base.diff
  echo "reverse_apply_files=$(grep -c '^patching file' "$HERE/apply_reverse.log") diff_bytes=$(wc -c < cmp_reverse_to_base.diff)"
  echo "== changed files =="
  diff -ruN --brief "$P/base" "$P/candidate" | sed 's#.*/mc6/##' | sort || true
} 2>&1 | tee "$HERE/verify_inputs.log"
