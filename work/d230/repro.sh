#!/bin/bash
# D230 repro. Uses assigned core 9 lock, V alias to frozen v8 kernels.
set -euo pipefail
ulimit -c 0 -f 16384
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
V=${V:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels}
L=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9
RUN="flock -x $L taskset -c 9"
F="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections -pthread"
I="-I$V/include -I$V/transport/include -I$V/runtime/src -I$V/runtime/include -I$V/hip"
python3 apply_delta.py
python3 make_bound2.py
python3 make_witness.py
$RUN g++ $F $I bound2.cpp $V/runtime/src/math.cpp -o bound2
$RUN g++ $F $I witness.cpp $V/runtime/src/math.cpp -o witness
$RUN g++ $F $I test_delta_runner.cpp $V/runtime/src/math.cpp -o test_delta_runner
$RUN ./bound2 check | tee check.log
$RUN ./witness | tee witness.log
$RUN ./test_delta_runner | tee test-delta.log
for t in 1 2 3; do $RUN ./bound2 time > trial-$t.csv 2> trial-$t.err; done
python3 -B stats2.py trial-1.csv trial-2.csv trial-3.csv > summary.csv
