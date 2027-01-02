#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    d93_schedule.cpp -o d93_schedule
