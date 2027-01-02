#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
HERE=$PWD
ROOT=/tmp/hm-delivery-study.CoKUaGGX/review
LOCK=$ROOT/cycle/limits/6
ulimit -c 0 -f 16384 -v 665600
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE" LC_ALL=C
(cd "$ROOT/cycle/pinned/y20" && sha256sum -c --quiet manifest.sha256)
(cd "$ROOT" && sha256sum -c --quiet "$HERE/inputs.sha256")
flock -x "$LOCK" taskset -c 6 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  -fno-fast-math -ffp-contract=off -o d248 d248.cpp
flock -x "$LOCK" taskset -c 6 ./d248 \
  --v "$ROOT/reference-v8/kernels" --y20 "$ROOT/cycle/pinned/y20/candidate" \
  --mode all --pairs 15 > results.txt
rm -f d248
(cd "$ROOT/cycle/pinned/y20" && sha256sum -c --quiet manifest.sha256)
(cd "$ROOT" && sha256sum -c --quiet "$HERE/inputs.sha256")
