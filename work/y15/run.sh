#!/usr/bin/env bash
# y15 build + run.  CPU only, one job, assigned core, 800 MiB address space, 16 MiB file cap.
# No network, no services, no HIP, no Cargo, no devices.
set -euo pipefail
cd "$(dirname "$0")"
CORE="${Y15_CORE:-6}"
ulimit -v 819200
ulimit -f 16384
python3 tools/extract_v8.py gen > gen/extract.log
g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off \
    -o y15_bin src/y15_main.cpp
taskset -c "$CORE" ./y15_bin RESULTS.txt
