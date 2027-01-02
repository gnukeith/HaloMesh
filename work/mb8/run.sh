#!/bin/bash
# mb8 · cohort finish reserve · executable model.
# Development research only. No engine, no Cargo, no network, no service.
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
cd -- "$(dirname -- "$0")"
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1

# Optional pinned-input check. HM_FFI must point at the pinned H src/ffi.rs.
if [ -n "${HM_FFI:-}" ]; then
  printf '%s  %s\n' \
    f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334 "$HM_FFI" \
    | sha256sum --quiet -c -
fi

flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 \
  taskset -c 11 prlimit --as=650000000 -- python3 -B model.py
