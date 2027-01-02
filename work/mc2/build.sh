#!/usr/bin/env bash
# mc2 build: regenerate the four arms from the pinned inputs, then compile one
# native CPU binary. Serialised on the assigned lock and core.
set -euo pipefail
cd "$(dirname "$0")"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6
if [ -z "${MC2_LOCKED:-}" ]; then
  export MC2_LOCKED=1
  exec flock -x "$LOCK" taskset -c 6 "$0" "$@"
fi
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD"
python3 splice.py
g++ -std=c++20 -O2 -fno-strict-aliasing -Wall -Wextra -Wno-unused-parameter -pthread \
    -I"$PWD" -I"$PWD/arms" harness.cpp -o mc2
echo "build ok: $(sha256sum mc2 | cut -d' ' -f1)"
