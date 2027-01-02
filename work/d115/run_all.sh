#!/bin/bash
# One job, CPU 4, <=800 MiB VSZ, file size cap 16384 blocks. Logs stay in work/d115.
set -u
cd "$(dirname "$0")"
ulimit -f 16384
g++ -O2 -std=c++20 -ffp-contract=off -fno-fast-math -Wall -Wextra -o d07_check d07_check.cpp
( ulimit -v 819200; taskset -c 4 ./d07_check ) > baseline.log 2>&1
brc=$?
: > controls.log
for m in wrong_width scale_transpose unrounded sign_drop floor_zero stale_keep_scale \
         oob_read half_swap strip_rotate pair_swap inv_bug no_clamp; do
    ( ulimit -v 819200; taskset -c 4 ./d07_check "$m" > "mut_${m}.log" 2>&1 )
    rc=$?
    first=$(grep -m1 '^FAIL' "mut_${m}.log")
    res=$(tail -1 "mut_${m}.log")
    printf '%-18s rc=%d %s | %s\n' "$m" "$rc" "$res" "$first" >> controls.log
done
echo "baseline_rc=$brc"
cat baseline.log
cat controls.log
