#!/usr/bin/env bash
# D199 reproducible host run.  Invoke as:
#   flock -x "$CYCLE/limits/11" taskset -c 11 bash work/d199/run.sh
# Env overrides: Q=compare-v1 dir (contains e224/), CYCLE=review/cycle dir.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
Q=${Q:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1}
CYCLE=${CYCLE:-$(cd "$Q/.." && pwd)}
NEU=$CYCLE/neurons
M=$CYCLE/e09/kernels/runtime/src/hm_ml5
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384

check_sha() {
    printf '%s  %s\n' "$2" "$1" | sha256sum -c - >/dev/null
}
# Q/e224 packet (assigned source files) + verbatim local d175_layout copy.
(cd "$Q/e224" && sha256sum -c "$HERE/inputs.sha256")
check_sha "$HERE/d175_layout.hpp" c1e4fddaba81275663741afd845c528a82528cb0f7e9bf5e1638e6802a3c7c63
# M, P, official docs, timed log.
check_sha "$M/hm_ml5_loader.h" efc51da456a9e6199817f11b5f554407980a2a661e9ce2b33e77d345e9152487
check_sha "$M/hm_ml5_loader.cpp" ea13897535b3272c3dc1090bed0c2271b0d6f40edb982eccce232d85c284410e
check_sha "$M/hm_ml5_json.h" 91fa2c30d3e554918408bda4679df95a3b8e3b385a4b42aa81f1580cda934f6b
check_sha "$NEU/params.json" 3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65
check_sha "$NEU/runs/bf16_relu2_w2_v2_bench.txt" 9934a77b5900a226c72639e79f09c4d986b85ce5d21243d830ffbfd646706474
check_sha "$NEU/official-model.txt" d946533e0630c027fc307a96bff44608f4d3198eb8882cbddb5fe07d93151348
check_sha "$NEU/official-moe.txt" 4a1eeb196129d38ae5d60f25ab56096e0ea967b0be123df62cde865e15f0c620
check_sha "$NEU/official-wide_residual.txt" 205ecdd61cec3f3367ffc29d70ae45471ff813d023942a2a001a738d3cf8faea
check_sha "$NEU/official-mlp.txt" fa90acbee467dc966ccf4ae367a70ad4b2ea9d43ef04d0fba81ef44ae6dbc1a7

g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
    -I"$HERE" -I"$M" "$HERE/d199_combine_test.cpp" "$M/hm_ml5_loader.cpp" \
    -o "$HERE/d199_test"
"$HERE/d199_test" "$NEU/params.json" "$NEU/runs/bf16_relu2_w2_v2_bench.txt" run \
    | tee "$HERE/d199_test.log"
