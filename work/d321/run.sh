#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/3" taskset -c 3 bash "$HERE/run.sh" locked "${1:-}"
fi
[[ $(taskset -pc $$) == *": 3" ]]
if [[ ${1:-} == --full ]]; then
    bash run_one.sh baseline
    bash run_one.sh compact
fi
printf '#include "dspine2_group_gate.hpp"\nint main() { return 0; }\n' > bool_witness.cpp
if g++ -std=c++20 -fsyntax-only -I mock -I inc_original bool_witness.cpp 2> bool_original.log; then
    echo "FAIL: original header compiled"; exit 1
else
    echo "original D269 header fails as expected: $(grep -m1 'invalid cast' bool_original.log)"
fi
g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -I mock -I inc_baseline bool_witness.cpp
g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -I mock -I inc_compact bool_witness.cpp
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread -I mock -I inc_compact pack_test.cpp -o pack_test
./pack_test
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off latevote.cpp -o latevote
./latevote
