#!/usr/bin/env bash
# D313 single command: verify assigned inputs/manifests/build-only hashes,
# strict g++ and clang++ builds under lock 5/core 5, run T=1/T=2 top-k=10
# 224-group producer->D304 integration + negative controls, verify executable
# native/fused refusals, require byte-identical cross-compiler results, clean
# all binaries/scratch, and write manifest.sha256.
set -euo pipefail
umask 077
lane=$(cd "$(dirname "$0")" && pwd)
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
q=$cycle/compare-v1
m=$cycle/e09/kernels/runtime/src/hm_ml5
cd "$lane"
run_started=$(date +%s)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
ulimit -c 0 -f 16384
lock() { flock -x "$cycle/limits/5" taskset -c 5 "$@"; }

rm -rf "$lane/.run"
mkdir -p "$lane/.run/tmp_gcc" "$lane/.run/tmp_clang"
trap 'rm -rf "$lane/.run"' EXIT
export TMPDIR="$lane/.run"

(cd "$cycle" && lock sha256sum --quiet -c "$lane/inputs.sha256")
(cd "$cycle" && lock sha256sum --quiet -c "$lane/buildonly.sha256")
for d in d295 d304 d281 me17 d245 d246 d262 d273 e224; do
  (cd "$q/$d" && lock sha256sum --quiet -c manifest.sha256)
done
echo "INPUTS OK: $(wc -l < inputs.sha256) assigned hashes + $(wc -l < buildonly.sha256) build-only transitive hashes + 9 manifests"

flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
inc=(-I"$q/d295" -I"$q/d273" -I"$q/d254" -I"$q/d244" -I"$q/d243" -I"$q/d204"
     -I"$q/d207" -I"$q/d185" -I"$q/d182" -I"$q/d187" -I"$q/d186"
     -I"$q/d202/src" -I"$q/d199" -I"$q/e224" -I"$q/d262" -I"$q/e-match"
     -I"$q/me16" -I"$q/me14" -I"$q/d304" -I"$m")

build() {
  local cc=$1 tag=$2
  (ulimit -v 1572864; lock "$cc" "${flags[@]}" -c "$m/hm_ml5_loader.cpp" -o ".run/loader_${tag}.o")
  (ulimit -v 1572864; lock "$cc" "${flags[@]}" -I"$q/d304" \
    -c d304_link.cpp -o ".run/d304_${tag}.o")
  (ulimit -v 1572864; lock "$cc" "${flags[@]}" "${inc[@]}" -c d313.cpp -o ".run/d313_${tag}.o")
  (ulimit -v 1572864; lock objcopy --redefine-sym main=e_match_fixture_main ".run/d313_${tag}.o")
  (ulimit -v 1572864; lock "$cc" "${flags[@]}" -c d313_main.cpp -o ".run/main_${tag}.o")
  (ulimit -v 1572864; lock "$cc" ".run/d313_${tag}.o" ".run/d304_${tag}.o" \
    ".run/loader_${tag}.o" ".run/main_${tag}.o" -o ".run/d313_${tag}")
}

echo "g++: $(g++ --version | head -n 1)"
build g++ gpp
(ulimit -v 665600; TMPDIR="$lane/.run/tmp_gcc" lock /usr/bin/time -f 'GCC_TIME wall_s=%e maxrss_kb=%M' \
  .run/d313_gpp "$lane/.run/tmp_gcc" > results.txt 2> .run/time_gcc.txt)
grep -q '^RESULT: PASS' results.txt

echo "clang++: $(clang++ --version | head -n 1)"
build clang++ clang
(ulimit -v 665600; TMPDIR="$lane/.run/tmp_clang" lock /usr/bin/time -f 'CLANG_TIME wall_s=%e maxrss_kb=%M' \
  .run/d313_clang "$lane/.run/tmp_clang" > results_clang.txt 2> .run/time_clang.txt)
grep -q '^RESULT: PASS' results_clang.txt
cmp results.txt results_clang.txt
echo "CROSS-COMPILER g++ and clang++ results identical"
{ cat .run/time_gcc.txt; cat .run/time_clang.txt; } > time.txt

refuse_mode() {
  local mode=$1 bin=$2 out=$3
  set +e
  lock "$bin" --mode "$mode" > "$out" 2>&1
  local rc=$?
  set -e
  [ "$rc" -eq 2 ] || { echo "FAIL $mode refusal rc=$rc"; cat "$out"; exit 1; }
}
refuse_mode native .run/d313_gpp native_refusal.txt
grep -q '^UNSUPPORTED earliest=gdp_projection_body_absent ' native_refusal.txt
grep -q 'gdp_projection_body_absent' native_refusal.txt
refuse_mode fused .run/d313_gpp fused_refusal.txt
grep -q '^UNSUPPORTED earliest=gdp_fused_mxfp8_linear_input_consumer_absent ' fused_refusal.txt
refuse_mode native .run/d313_clang .run/native_clang.txt
refuse_mode fused .run/d313_clang .run/fused_clang.txt
cmp native_refusal.txt .run/native_clang.txt
cmp fused_refusal.txt .run/fused_clang.txt
echo "EXECUTABLE REFUSALS OK native+fused exit=2 cross-compiler identical"

echo "RUN_TOTAL wall_s=$(( $(date +%s) - run_started ))" >> time.txt
tail -1 results.txt
cat time.txt
sha256sum PLAN.md d313.cpp d313_main.cpp d304_link.cpp run.sh inputs.sha256 buildonly.sha256 \
  results.txt results_clang.txt time.txt native_refusal.txt fused_refusal.txt > manifest.sha256
[ -f REPORT.md ] && sha256sum REPORT.md >> manifest.sha256
echo "MANIFEST"
cat manifest.sha256
