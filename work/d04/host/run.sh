#!/bin/sh
# D04 host differential. Development CPU only, one job, assigned core.
set -e
cd "$(dirname "$0")/.."
V8=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
python3 -I -B host/extract.py > out/manifest.log
taskset -c 1 clang++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math \
  -Wall -Wextra -Wno-unknown-pragmas -Wno-unused-parameter \
  -I host -I out -I proto -I "$V8/hip" -I "$V8/include" \
  -o out/diff host/diff.cpp
# The harness exit status is the result: any mismatch must fail the run.
set +e
taskset -c 1 ./out/diff 4 > out/diff.log 2>&1
status=$?
set -e
cat out/diff.log
exit $status
