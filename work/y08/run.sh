#!/usr/bin/env bash
# y08 build + run.  CPU only, one job, assigned core, 750 MiB, 16 MiB file cap.
set -euo pipefail
cd "$(dirname "$0")"
CORE="${Y08_CORE:-15}"
ulimit -v 786432
ulimit -f 16384
python3 tools/extract_v8.py gen > gen/extract.log
g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off \
    -o y08_bin src/y08_main.cpp
taskset -c "$CORE" ./y08_bin RESULTS.txt
