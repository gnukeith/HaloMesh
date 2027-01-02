#!/usr/bin/env bash
# D295 single command: verify pinned inputs/manifests, strict g++/clang++ build,
# run persistent_lease vs full_copy_checked on T=1/2/8 224-group fixtures,
# negatives + 2 adapter-guard mutants, cross-compiler exact, clean scratch.
set -euo pipefail
umask 077
lane=$(cd "$(dirname "$0")" && pwd)
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
q=$cycle/compare-v1
m=$cycle/e09/kernels/runtime/src/hm_ml5
cd "$lane"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
ulimit -c 0 -f 16384
lock() { flock -x "$cycle/limits/4" taskset -c 4 "$@"; }
rm -rf "$lane/.run"
mkdir -p "$lane/.run/tmp"
trap 'rm -rf "$lane/.run"' EXIT
export TMPDIR="$lane/.run"

(cd "$cycle" && lock sha256sum --quiet -c "$lane/inputs.sha256")
for d in d273 d281 d243 d245 d246 me16 e224; do
  (cd "$q/$d" && lock sha256sum --quiet -c manifest.sha256)
done
(cd "$q/me16" && lock sha256sum --quiet -c generated.sha256)
echo "INPUTS OK: $(wc -l < "$lane/inputs.sha256") cycle-relative hashes + 7 assigned manifests + me16 generated"

flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
inc=(-I"$lane" -I"$q/d273" -I"$q/d254" -I"$q/d244" -I"$q/d243" -I"$q/d204"
     -I"$q/d207" -I"$q/d185" -I"$q/d182" -I"$q/d187" -I"$q/d186"
     -I"$q/d202/src" -I"$q/d199" -I"$q/e224" -I"$q/d262" -I"$q/e-match"
     -I"$q/me16" -I"$q/me14" -I"$m")

build() {
  local cc=$1 tag=$2
  (ulimit -v 1572864; lock "$cc" "${flags[@]}" "${inc[@]}" -c "$m/hm_ml5_loader.cpp" -o ".run/loader_${tag}.o")
  (ulimit -v 1572864; lock "$cc" "${flags[@]}" "${inc[@]}" -c d295.cpp -o ".run/d295_${tag}.o")
  lock objcopy --redefine-sym main=d295_fixture_main ".run/d295_${tag}.o"
  (ulimit -v 1572864; lock "$cc" "${flags[@]}" -c d295_main.cpp -o ".run/main_${tag}.o")
  lock "$cc" ".run/d295_${tag}.o" ".run/main_${tag}.o" ".run/loader_${tag}.o" -o ".run/d295_${tag}"
}

echo "g++: $(g++ --version | head -n 1)"
build g++ gpp
mkdir -p .run/tmp_gcc
(ulimit -v 665600; TMPDIR="$lane/.run/tmp_gcc" lock /usr/bin/time -f 'GCC_TIME wall_s=%e maxrss_kb=%M' \
  .run/d295_gpp "$lane/.run/tmp_gcc" > results.txt 2> .run/time_gcc.txt)
echo "clang++: $(clang++ --version | head -n 1)"
build clang++ clang
mkdir -p .run/tmp_clang
(ulimit -v 665600; TMPDIR="$lane/.run/tmp_clang" lock /usr/bin/time -f 'CLANG_TIME wall_s=%e maxrss_kb=%M' \
  .run/d295_clang "$lane/.run/tmp_clang" > results_clang.txt 2> .run/time_clang.txt)
cmp results.txt results_clang.txt
echo "CROSS-COMPILER g++ and clang++ results identical" > /dev/null
{ cat .run/time_gcc.txt; cat .run/time_clang.txt; } > time.txt
tail -1 results.txt
cat time.txt

run_mutant() {
  local name=$1 file=$2 old=$3 new=$4 marker=$5
  local dir="$lane/.run/mut"
  rm -rf "$dir"; mkdir -p "$dir/tmp"
  cp d295_adapter.hpp d295.cpp d295_main.cpp "$dir/"
  python3 - "$dir/$file" "$old" "$new" <<'PY'
import sys
p, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p).read()
if old not in s:
    raise SystemExit("mutation target missing in " + p)
open(p, "w").write(s.replace(old, new, 1))
PY
  (ulimit -v 1572864; lock g++ "${flags[@]}" "${inc[@]}" -c "$dir/d295.cpp" -o "$dir/d295.o")
  lock objcopy --redefine-sym main=d295_fixture_main "$dir/d295.o"
  lock g++ "$dir/d295.o" .run/main_gpp.o .run/loader_gpp.o -o "$dir/t"
  if (ulimit -v 665600; TMPDIR="$dir/tmp" lock "$dir/t" "$dir/tmp" > "$dir/out.txt" 2>&1); then
    echo "unexpected mutant pass: $name" >&2; exit 1
  fi
  local hit
  hit=$(grep -E -- "$marker" "$dir/out.txt" | head -n 1 || true)
  if [ -z "$hit" ]; then
    echo "mutant failed without marker '$marker': $name" >&2
    tail -5 "$dir/out.txt" >&2; exit 1
  fi
  echo "MUTANT PASS $name: $hit" >> results.txt
}

run_mutant "layer_guard_off" d295_adapter.hpp \
  'if (t.layer != key.layer || t.group != key.group) return {Err::WrongLayer, g};' \
  'if (false && (t.layer != key.layer || t.group != key.group)) return {Err::WrongLayer, g};' \
  'FAIL \[neg\] wrong_layer'
run_mutant "consumer_gate_off" d295.cpp \
  'if (ve != me14::kOk) return TailOut{};' \
  'if (false && ve != me14::kOk) return TailOut{};' \
  'FAIL \[neg\] checked residual consumer rejects bad slot tag'

echo "ALL D295 CHECKS PASS" >> results.txt
lock sha256sum d295_adapter.hpp d295.cpp d295_main.cpp run.sh PLAN.md inputs.sha256 \
  results.txt results_clang.txt time.txt > manifest.sha256
[ -f REPORT.md ] && sha256sum REPORT.md >> manifest.sha256
cat manifest.sha256
