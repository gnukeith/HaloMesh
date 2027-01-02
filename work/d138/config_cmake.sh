#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
rm -rf cmake-off cmake-on cmake-bad
cmake -S "$C" -B cmake-off -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc -DHALOMESH_ACCELERATOR_TESTS=OFF >/dev/null
echo "OFF tests:"; ctest --test-dir cmake-off -N | sed -n '/Test #/p'
cmake -S "$C" -B cmake-on -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc -DHALOMESH_ACCELERATOR_TESTS=ON >/dev/null
echo "ON tests:"; ctest --test-dir cmake-on -N | sed -n '/Test #/p'
echo "default:"; cmake -S "$C" -B cmake-def -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc >/dev/null 2>&1 || true; grep -n "HALOMESH_ACCELERATOR_TESTS" cmake-def/CMakeCache.txt 2>/dev/null || true
if cmake -S "$C" -B cmake-bad -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc -DHALOMESH_ACCELERATOR_TESTS=TRUE > cmake-bad.log 2>&1; then echo "BAD accepted"; else echo "BAD rejected"; tail -3 cmake-bad.log; fi
