#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
run_caller() { # root label
  if python3 -B "$C/runtime/tests/test_dist_index_caller.py" "$1" > "$2.out" 2>&1; then echo "$2: UNEXPECTED PASS"; else echo "$2: expected FAIL ($(tail -2 "$2.out" | tr '\n' ' '))"; fi
}
run_yoco() { # root label
  if g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -DHM_TIER1_EAGER_FUSIONS=0 -I "$1/runtime/src" -I "$1/runtime/include" -I "$1/include" -I "$1/transport/include" -I "$1/hip" \
    test_yoco_new.cpp -o "test_yoco_$2" >"$2.build" 2>&1 && "./test_yoco_$2" >"$2.out" 2>&1; then
    echo "$2: UNEXPECTED PASS"
  else
    echo "$2: expected FAIL ($(tail -2 "$2.out" 2>/dev/null | tr '\n' ' '))"
  fi
}
rm -rf neg1 neg2 neg3
cp -a "$C" neg1
python3 - <<'PY'
from pathlib import Path
p=Path('neg1/runtime/src/schedule.cpp'); s=p.read_text()
old='    if (!active() || !count) return false;\n    const unsigned lo = p0 + row, hi = lo + count;'
new='    if (!active() || !count) return false;\n    return true;\n    const unsigned lo = p0 + row, hi = lo + count;'
assert old in s; p.write_text(s.replace(old,new))
PY
run_caller "$PWD/neg1" caller_neg_late_dead
run_yoco "$PWD/neg1" yoco_neg_late_dead

cp -a "$C" neg2
python3 - <<'PY'
from pathlib import Path
p=Path('neg2/runtime/src/dist_index.hpp'); s=p.read_text()
old='    for (uint32_t i = 0; i < row_count; ++i) frame[size_t(i) * sw] = 0u;'
new='    for (uint32_t i = 0; i < row_count; ++i) frame[size_t(i) * sw + 1] = 0u;'
assert old in s; p.write_text(s.replace(old,new))
PY
run_caller "$PWD/neg2" caller_neg_stamp
run_yoco "$PWD/neg2" yoco_neg_stamp

cp -a "$C" neg3
python3 - <<'PY'
from pathlib import Path
p=Path('neg3/runtime/src/dist_index.hpp'); s=p.read_text()
old='    return !len || blocks[std::min(kTopBlocks, n_blocks) - 1u] == (len - 1u) / 8u;'
new='    return true;'
assert old in s; p.write_text(s.replace(old,new))
PY
run_caller "$PWD/neg3" caller_neg_pin
run_yoco "$PWD/neg3" yoco_neg_pin
