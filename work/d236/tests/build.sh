#!/usr/bin/env bash
# build mf2 + mf8 producer hosts from pinned inputs (f15+mf2+mf6c+mf8)
set -euo pipefail
W="$(cd "$(dirname "$0")/.." && pwd)"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V=$C/compare-v1
B=$W/build
rm -rf "$B"; mkdir -p "$B/src" "$B/inc_mf2" "$B/inc_mf8"
cp -a "$C/pinned/f15/candidate" "$B/src/mf2tree"
patch --batch --fuzz=0 -s -p1 -d "$B/src/mf2tree" < "$V/mf2/patch/mf2_producer_accounting.patch"
cp -a "$B/src/mf2tree" "$B/src/mf8tree"
patch --batch --fuzz=0 -s -p1 -d "$B/src/mf8tree" < "$V/mf6c/patch/mf6_producer_observation.patch"
patch --batch --fuzz=0 -s -p1 -d "$B/src/mf8tree" < "$V/mf8/patch/mf8_producer_repair.patch"
for t in mf2 mf8; do
  python3 "$V/d165/extract.py" "$B/src/${t}tree" "$B/inc_$t" > "$B/extract_$t.log"
  if grep -q ABSENT "$B/inc_$t"/gen_{plan,emit_spec,emit_plain,tail,funcs}.inc; then echo "ABSENT $t" >&2; exit 2; fi
  g++ -std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -I "$B/src/${t}tree/runtime/src" -I "$B/inc_$t" -o "$B/host_$t" "$V/d165/host.cpp"
  echo "built host_$t"
done
