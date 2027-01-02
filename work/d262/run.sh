#!/bin/bash
# D262 single command: verify inputs/manifests, build strict, run under lock 4,
# cross-check g++ vs clang++, hash artifacts, remove objects/binaries.
set -euo pipefail
umask 077
lane=$(cd "$(dirname "$0")" && pwd)
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
q=$cycle/compare-v1
m=$cycle/e09/kernels/runtime/src/hm_ml5
cd "$lane"
export TMPDIR="$lane" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
ulimit -c 0 -f 16384 -v 665600
lock() { flock -x "$cycle/limits/4" taskset -c 4 "$@"; }

lock bash -c "cd '$cycle' && sha256sum --quiet -c '$lane/inputs.sha256'"
for d in me15 me14 d245; do
  (cd "$q/$d" && lock sha256sum --quiet -c manifest.sha256)
done

flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
inc=(-I"$q/e-match" -I"$q/d199" -I"$q/d187" -I"$q/d186" -I"$q/me14" -I"$m" -I"$lane")
trap 'rm -f "$lane"/d262_*.o "$lane"/d262-host "$lane"/d262-clang-host' EXIT

build() {
  local cc=$1 out=$2
  lock "$cc" "${flags[@]}" "${inc[@]}" -c "$lane/d262.cpp" -o "$lane/d262_${cc}.o"
  lock objcopy --redefine-sym main=d262_fixture_main "$lane/d262_${cc}.o"
  lock "$cc" "${flags[@]}" "${inc[@]}" -c "$lane/d262_main.cpp" -o "$lane/d262_main_${cc}.o"
  lock "$cc" "$lane/d262_${cc}.o" "$lane/d262_main_${cc}.o" -o "$lane/$out"
}

build g++ d262-host
lock /usr/bin/time -f "elapsed=%e maxrss_kb=%M" ./d262-host > results.txt 2> time.txt
tail -1 results.txt
cat time.txt

build clang++ d262-clang-host
lock ./d262-clang-host > results_clang.txt
tail -1 results_clang.txt
cmp results.txt results_clang.txt
echo "CROSS-COMPILER g++ and clang++ outputs identical"

sha256sum results.txt results_clang.txt d262.cpp d262_main.cpp run.sh PLAN.md REPORT.md \
          scan_headers.py headers.txt inputs.sha256 > manifest.sha256
cat manifest.sha256
