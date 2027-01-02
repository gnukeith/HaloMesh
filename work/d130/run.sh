#!/bin/sh
set -eu
umask 077
ulimit -c 0
ulimit -f 16384
export TMPDIR="$PWD"
export PYTHONDONTWRITEBYTECODE=1
bin=$(mktemp "$PWD/.splitbank.XXXXXXXX")
trap 'rm -f "$bin"' EXIT
g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -o "$bin" "$PWD/splitbank.cpp"
ulimit -v 655360
"$bin" > "$PWD/results.txt"
