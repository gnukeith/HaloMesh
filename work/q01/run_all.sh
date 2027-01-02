#!/bin/bash
# Q01 reproduction. One job, assigned core, bounded memory and file size.
set -euo pipefail
cd "$(dirname "$0")"
./build.sh
mkdir -p out
ulimit -f 16384
ulimit -v 460800
for s in layout reads impossible tile spec residency mixed exact isolation cold; do
  stdbuf -o0 taskset -c 12 ./q01 "$s" > "out/$s.txt" 2>&1
done
sha256sum q01_planner.hpp q01_exact.hpp q01_sched.hpp q01_main.cpp build.sh run_all.sh out/*.txt
