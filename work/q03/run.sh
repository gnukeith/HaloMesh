#!/bin/bash
# Q03 lane: rebuild and rerun every CPU check on the assigned core.
# Usage: ./run.sh [quick]
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-full}"
ulimit -f 16384
ulimit -v 768000

echo "== 1. patch still applies -p1 against pinned/q02/candidate =="
rm -rf verify && mkdir verify
cp -a /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q02/candidate verify/tree
( cd verify/tree && patch -p1 --dry-run < ../../q03.patch && patch -p1 < ../../q03.patch )
diff -q verify/tree/hip/linear.hip candidate/hip/linear.hip
cmp verify/tree/hip/grouped.hpp /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q02/candidate/hip/grouped.hpp
echo "   ok: only hip/linear.hip differs from the pinned candidate"

echo "== 2. unchanged cycle/q02 test against the patched headers =="
taskset -c 11 g++ -std=c++20 -O2 -Wall -Wextra -I candidate/hip -I candidate/include \
    q02ref/q02_test.cpp -o q02_patched_test
taskset -c 11 ./q02_patched_test quick > q02_patched_quick.out

echo "== 3. q03 differential, alias probe and source controls =="
taskset -c 11 g++ -std=c++20 -O2 -Wall -Wextra -I candidate/hip -I candidate/include \
    q03_test.cpp -o q03_test
taskset -c 11 ./q03_test candidate/hip/linear.hip orig/hip/linear.hip "$mode" > "q03_$mode.out"
tail -1 "q03_$mode.out"

echo "== 4. host-target promotion mechanism probe =="
./sroa_probe.sh

echo "== 5. predicted VGPR / LDS table from the q02 audit CSVs =="
python3 -B table.py
