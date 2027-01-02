#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1
CORE=1
if [[ "${D233_LOCKED:-0}" != 1 ]]; then
  export D233_LOCKED=1
  exec flock -x "$LOCK" taskset -c "$CORE" bash "$0" "$@"
fi
export TMPDIR="$PWD"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384

sha256sum -c --quiet inputs.sha256
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  d233.cpp -o d233.bin
trap 'rm -f d233.bin' EXIT
./d233.bin > out.txt
python3 -B oracle.py out.txt > oracle.txt
cat oracle.txt
sha256sum -c --quiet inputs.sha256
