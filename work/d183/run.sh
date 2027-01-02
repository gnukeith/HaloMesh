#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0 -f 16384
export TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
job() { flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1 taskset -c 1 "$@"; }
flags=(-std=c++20 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
work="$TMPDIR/d183.$$"
mkdir -p "$work"
trap 'rm -rf "$work"' EXIT

echo "== hashes =="
sha256sum dense_orig.hip reference_orig.hip w2_dense2.hip check.cpp mutants.py
echo "== counts =="
job python3 counts.py | tee "$work/counts.log"
echo "== g++ O3 full =="
g++ --version | head -n 1
job g++ "${flags[@]}" -O3 -DNDEBUG check.cpp -o "$work/check_g"
job "$work/check_g" | tee "$work/g.log"
echo "== clang++ O3 full =="
clang++ --version | head -n 1
job clang++ "${flags[@]}" -O3 -DNDEBUG check.cpp -o "$work/check_c"
job "$work/check_c" | tee "$work/c.log"
echo "== clang++ ASan+UBSan quick =="
export ASAN_OPTIONS=quarantine_size_mb=16
job clang++ "${flags[@]}" -O1 -fsanitize=address,undefined -fno-sanitize-recover=all \
    check.cpp -o "$work/check_asan"
job "$work/check_asan" --quick | tee "$work/asan.log"

echo "== mutants (quick suite, each must FAIL) =="
cp check.cpp dense_orig.hip reference_orig.hip "$work/"
for m in row_swap finish_col_swap p_tree_flat finish_tree_swap mul_order \
         drop_tail_j drop_inf_x drop_asc_mantissa drop_asc_zero \
         drop_scale_hi drop_scale_lo drop_pad_sib drop_result_check grid_div128; do
    python3 mutants.py w2_dense2.hip "$work/w2_dense2.hip" "$m"
    job g++ "${flags[@]}" -O2 -DNDEBUG "$work/check.cpp" -o "$work/check_m"
    if job "$work/check_m" --quick >"$work/m.log" 2>&1; then
        echo "UNEXPECTED MUTANT PASS $m" >&2
        exit 1
    fi
    printf 'mutant %-20s FAIL: %s\n' "$m" "$(grep -m1 '^FAIL ' "$work/m.log" || tail -n1 "$work/m.log")"
    cp w2_dense2.hip "$work/w2_dense2.hip"
done
echo "PASS all"
