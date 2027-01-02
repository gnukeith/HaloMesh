#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384 -v 665600
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
exec flock -x "$cycle/limits/7" taskset -c 7 bash -euc '
  dir=$(mktemp -d)
  trap "rm -rf \"$dir\"" EXIT
  bins=()
  for c in g++ clang++; do
    "$c" -O2 -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror study.cpp -o "$dir/study_$c"
    "$dir/study_$c" > "$dir/normal_$c.txt"
    bins+=("$dir/study_$c")
  done
  cmp "$dir/normal_g++.txt" "$dir/normal_clang++.txt"
  cat "$dir/normal_g++.txt" | tee results.txt
  : > controls.txt
  for m in wrong_rotation wrong_reduce no_d_margin no_zero tie_ge stale_honored addmain_pruned sampled_pruned; do
    if "${bins[0]}" --mutant "$m" > "$dir/mut_$m.txt" 2>&1; then
      echo "CONTROL_UNEXPECTED_PASS $m" | tee -a controls.txt
      cat "$dir/mut_$m.txt"
      exit 1
    else
      msg=$(grep -m1 "^FAIL " "$dir/mut_$m.txt" || true)
      echo "CONTROL_REJECTED $m :: ${msg:-exit_nonzero}" | tee -a controls.txt
    fi
  done
'
