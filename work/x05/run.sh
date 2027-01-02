#!/bin/sh
# Reproduce every x05 result. Host-only: no HIP, no RDMA, no device, no network.
# One job, assigned core 11, bounded file size, bounded virtual memory.
set -e
cd "$(dirname "$0")"
REF=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
ulimit -f 16384
g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra \
    -I"$REF/transport/include" x05_tests.cpp -o x05_tests
taskset -c 11 ./x05_tests
python3 verify_x05_facts.py
