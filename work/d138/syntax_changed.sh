#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
for f in runtime/src/schedule.cpp runtime/src/forward.cpp runtime/src/engine.cpp runtime/src/collectives.cpp runtime/src/prefix.cpp runtime/src/spec.cpp; do
  g++ -std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=0 \
    -I "$C/runtime/src" -I "$C/runtime/include" -I "$C/include" -I "$C/transport/include" -I "$C/hip" \
    -fsyntax-only "$C/$f"
  echo "syntax OK $f"
done
