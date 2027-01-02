#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0 -f 16384
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
job() { flock -x "$C/limits/5" taskset -c 5 "$@"; }
flags=(-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
sha256sum -c <<'SHA'
c1a786ce139ae49595a7492fa0f1c135f04fb0bfa332d53e90a4e8efde28d069  w2.hip
SHA
sha256sum -c <<'SHA'
c1a786ce139ae49595a7492fa0f1c135f04fb0bfa332d53e90a4e8efde28d069  /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/a139/w2.hip
786c2f4178459664f396abfdc06e44ce978f9b24038f82456c9459d07fedf3e2  /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/a139/test.cpp
SHA
cp "$C/compare-v1/a139/test.cpp" a139_test_ref.cpp
sed 's/preserve_zero |= .*$/;/' w2.hip > w2_noguard.hip
sed 's/25u << 23/1u << 23/' w2.hip > w2_t126.hip
sed 's/25u << 23/3u << 23/' w2.hip > w2_t124.hip
sed 's/25u << 23/5u << 23/' w2.hip > w2_t122.hip
sed 's/25u << 23/9u << 23/' w2.hip > w2_t118.hip
sed 's/preserve_zero |= mag != 0 && mag < (25u << 23);/preserve_zero |= (mag - 1u) < ((25u << 23) - 1u);/' w2.hip > w2_range.hip
for spec in "0 w2.hip" "1 w2_noguard.hip" "2 w2_t126.hip" "3 w2_t124.hip" "5 w2_t122.hip" "9 w2_t118.hip" "7 w2_range.hip"; do
  set -- $spec
  job g++ "${flags[@]}" -O2 -DVAR=$1 -DW2H="\"$2\"" guard.cpp -o "guard_v$1"
done
mkdir -p logs
rc=0
for v in 0 1 2 3 5 9 7; do
  set +e
  job "./guard_v$v" > "logs/v$v.log" 2>&1
  st=$?
  set -e
  echo "VARIANT $v exit=$st"
  if [ "$v" = 0 ] || [ "$v" = 9 ] || [ "$v" = 7 ]; then
    [ $st -eq 0 ] || rc=1
  else
    [ $st -ne 0 ] || { echo "EXPECTED NEGATIVE CONTROL FAILURE FOR $v"; rc=1; }
  fi
done
job g++ "${flags[@]}" -O3 -DNDEBUG a139_test_ref.cpp -o a139_ref
set +e
job ./a139_ref > logs/a139_ref.log 2>&1
st=$?
set -e
echo "A139_BASELINE exit=$st"
[ $st -eq 0 ] || rc=1
exit $rc
