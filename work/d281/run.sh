#!/bin/bash
# D281 single command: verify pinned inputs/manifests, strict g++/clang++ build,
# run under lock 5, cross-compiler identical, hex replay, manifest, clean objects.
set -euo pipefail
umask 077
lane=$(cd "$(dirname "$0")" && pwd)
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
q=$cycle/compare-v1
m=$cycle/e09/kernels/runtime/src/hm_ml5
cd "$lane"
export TMPDIR="$lane" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
ulimit -c 0 -f 16384 -v 665600
lock() { flock -x "$cycle/limits/5" taskset -c 5 "$@"; }

lock sha256sum --quiet -c "$lane/inputs.sha256"
for d in d243 d187 d199 me14 d262 me16; do
  (cd "$q/$d" && lock sha256sum --quiet -c manifest.sha256)
done
(cd "$q/me16" && lock sha256sum --quiet -c generated.sha256)
(cd "$q/e-match" && lock sha256sum --quiet -c manifest.sha256)
echo "INPUTS OK: $(wc -l < "$lane/inputs.sha256") hashes + 7 assigned manifests + me16 generated.sha256"

flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
inc=(-I"$q/d262" -I"$q/me16" -I"$q/me14" -I"$q/d243" -I"$q/d204" -I"$q/d207"
     -I"$q/d185" -I"$q/d182" -I"$q/d187" -I"$q/d186" -I"$q/d202/src"
     -I"$q/d199" -I"$q/e-match" -I"$m")
trap 'rm -f "$lane"/d281_*.o "$lane"/d281-host "$lane"/d281-clang-host' EXIT

build() {
  local cc=$1 out=$2 tag=$3
  lock "$cc" "${flags[@]}" "${inc[@]}" -c d281.cpp -o "$lane/d281_${tag}.o"
  lock objcopy --redefine-sym main=d281_fixture_main "$lane/d281_${tag}.o"
  lock "$cc" "${flags[@]}" "${inc[@]}" -c d281_main.cpp -o "$lane/d281_main_${tag}.o"
  lock "$cc" "$lane/d281_${tag}.o" "$lane/d281_main_${tag}.o" -o "$lane/$out"
}

build g++ d281-host gpp
lock /usr/bin/time -f "elapsed=%e maxrss_kb=%M" ./d281-host > results.txt 2> time.txt
tail -1 results.txt
cat time.txt

build clang++ d281-clang-host clang
lock ./d281-clang-host > results_clang.txt
tail -1 results_clang.txt
cmp results.txt results_clang.txt
echo "CROSS-COMPILER g++ and clang++ outputs identical"

# executable hex replay (frozen ME16 intermediates)
lock ./d281-host --from-hex "$q/me16/d262_input_t1-k10.hex" > replay_t1.txt
lock ./d281-host --from-hex "$q/me16/d262_input_t8-k10.hex" > replay_t8.txt
for t in t1-k10 t8-k10; do
  f=replay_${t%-k10}.txt
  base=$(sed -n "s/.*BASE case=$t S=1 .*read_fnv=\([0-9a-f]*\).*/\1/p" results.txt | head -1)
  rep=$(sed -n 's/.*read_fnv=\([0-9a-f]*\).*/\1/p' "$f")
  [ -n "$base" ] && [ "$base" = "$rep" ] || { echo "REPLAY MISMATCH $t $base vs $rep"; exit 1; }
done
echo "HEX REPLAY read_fnv matches in-process BASE for t1-k10 and t8-k10"

sha256sum results.txt results_clang.txt d281.cpp d281_main.cpp run.sh PLAN.md \
          inputs.sha256 replay_t1.txt replay_t8.txt time.txt > manifest.sha256
[ -f REPORT.md ] && sha256sum REPORT.md >> manifest.sha256
cat manifest.sha256
