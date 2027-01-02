#!/usr/bin/env bash
set -euo pipefail
ROOT=/workspace/HaloMesh
PIN=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/d106
cd "$ROOT/work/d109"
echo "== input hashes =="
sha256sum "$PIN/candidate.patch" "$PIN/manifest.sha256"
(cd "$PIN" && sha256sum -c manifest.sha256 >/dev/null && echo "manifest: 253/253 OK")
python3 extract.py
echo "== compile (release flags) =="
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -I"$PIN/candidate/include" -I. witness.cpp -o witness
echo "== run (taskset 9, ulimit -v 819200 KiB, -f 16384) =="
ulimit -f 16384
ulimit -v 819200
taskset -c 9 ./witness > run.log 2>&1
tail -n 4 run.log
