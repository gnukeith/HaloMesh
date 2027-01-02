#!/bin/bash
# Q01 build. Host only: no HIP, no Cargo, no device, no network.
set -euo pipefail
cd "$(dirname "$0")"
V8=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
g++ -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    -I "$V8/hip" -I "$V8/include" -I . \
    -o q01 q01_main.cpp
echo "built q01"
