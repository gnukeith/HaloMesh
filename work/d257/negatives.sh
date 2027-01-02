#!/bin/bash
set -u
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/workspace/HaloMesh/work/d257/scratch
C20=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate
W=/workspace/HaloMesh/work/d257
OUT=$W/out
CF="-std=c++20 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -I$C20/include -I$C20/runtime/include -I$C20/runtime/src -I$C20/hip -I$C20/transport/include"
echo "== neg1 rolling ring 191->190 (harness) =="
g++ -I$W/mut1 $CF $W/rolling_split_test.cpp -o $OUT/neg1 2>/dev/null
set +e; timeout 120 $OUT/neg1 > $OUT/neg1.log 2>&1; rc=$?; set -e
head -3 $OUT/neg1.log; echo "neg1 rc=$rc"; [ $rc -ne 0 ]
echo "== neg2 split_kv_index dense<= (supplied test) =="
g++ -I$W/mut2 $CF -I$OUT $C20/runtime/tests/test_split_kv.cpp -o $OUT/neg2
set +e; $OUT/neg2 > $OUT/neg2.log 2>&1; rc=$?; set -e
head -3 $OUT/neg2.log; echo "neg2 rc=$rc"; [ $rc -ne 0 ]
echo "== neg3 attention_row k<=split (supplied test) =="
g++ -I$W/mut3 $CF -I$OUT $W/mut3/test_split_kv.cpp -o $OUT/neg3
set +e; $OUT/neg3 > $OUT/neg3.log 2>&1; rc=$?; set -e
head -3 $OUT/neg3.log; echo "neg3 rc=$rc"; [ $rc -ne 0 ]
echo "== neg4 kernel tail map slot constant (extract+supplied test) =="
python3 $W/mut4/runtime/tests/extract_split_kv.py $W/mut4/split_host.inc
g++ -I$W/mut4 $CF $C20/runtime/tests/test_split_kv.cpp -o $OUT/neg4
set +e; $OUT/neg4 > $OUT/neg4.log 2>&1; rc=$?; set -e
head -3 $OUT/neg4.log; echo "neg4 rc=$rc"; [ $rc -ne 0 ]
echo ALL_NEGATIVES_CAUGHT
