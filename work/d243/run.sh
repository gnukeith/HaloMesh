#!/usr/bin/env bash
# D243: one-command D186->D204/D207->dense4/masked/D5 join + fault suite.
# Core 0 lock, ulimit -c 0 -f 16384, scratch under work/d243, nothing global.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
CYCLE="${CYCLE_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
Q="$CYCLE/compare-v1"
M="$CYCLE/e09/kernels/runtime/src/hm_ml5"
CORE=0
LOCK="$CYCLE/limits/$CORE"
umask 077
ulimit -c 0
cur_f="$(ulimit -f)"
if [ "$cur_f" != "unlimited" ] && [ "$cur_f" -lt 16384 ]; then
    ulimit -f 16384
fi
export PYTHONDONTWRITEBYTECODE=1
WORK="$HERE/.run"
rm -rf "$WORK"
mkdir -p "$WORK/run_gcc" "$WORK/run_clang"
export TMPDIR="$WORK"
trap 'rm -rf "$WORK"' EXIT
job() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
incs=(-I"$HERE" -I"$Q/d204" -I"$Q/d207" -I"$Q/d185" -I"$Q/d182"
      -I"$Q/d187" -I"$Q/d186" -I"$Q/e224" -I"$Q/d202/src" -I"$M")
{
    echo "D243 run: core=$CORE lock=limits/$CORE cycle=$CYCLE"
    for d in d202 d204 d207 d185 d186 d187 e224 e-match; do
        (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
        if [ -f "$Q/$d/supplement.sha256" ]; then
            (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
        fi
    done
    echo "manifests OK: d202(+sup) d204(+sup) d207(+sup) d185 d186 d187 e224 e-match"
    (cd "$CYCLE" && sha256sum -c --quiet "$HERE/inputs.sha256")
    echo "inputs OK: $(wc -l < "$HERE/inputs.sha256") hashes"
    echo "host: g++ $(g++ -dumpfullversion 2>/dev/null || g++ --version | head -1) clang++ $(clang++ --version | head -n1 | awk '{print $3}')"
    echo "source hashes:"
    sha256sum d243_bridge.hpp d243_join_check.cpp run.sh PLAN.md
} > "$WORK/header.txt"

job g++ "${flags[@]}" "${incs[@]}" d243_join_check.cpp "$M/hm_ml5_loader.cpp" -o "$WORK/d243_gcc"
cp "$WORK/header.txt" results.txt
job /usr/bin/time -v "$WORK/d243_gcc" "$WORK/run_gcc" >> results.txt 2> time.txt

job clang++ "${flags[@]}" "${incs[@]}" d243_join_check.cpp "$M/hm_ml5_loader.cpp" -o "$WORK/d243_clang"
cp "$WORK/header.txt" results_clang.txt
job /usr/bin/time -v "$WORK/d243_clang" "$WORK/run_clang" >> results_clang.txt 2> time_clang.txt

# g++ and clang++ must agree on every line except host-reported TIME_MS.
diff <(grep -v '^TIME_MS' results.txt) <(grep -v '^TIME_MS' results_clang.txt)
grep -E 'PASS d243|SUMMARY|KSHARD|POST_|NEG_|SWAP_|CASE_RESULT|PER_TOKEN_COPIES' results.txt | tail -n 20
echo "ALL D243 CROSS-BUILD CHECKS PASS (g++ == clang++)"
