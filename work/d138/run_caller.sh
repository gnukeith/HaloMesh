#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp"
exec taskset -c 0 python3 -B /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate/runtime/tests/test_dist_index_caller.py /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
