#!/usr/bin/env bash
# Discriminating controls for the E09 harness.
#
# Each mutation is applied to a throwaway copy of the loader.  The harness
# must fail; a mutation that survives means the tests do not actually check
# the behaviour they claim to check.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORE="${E09_CORE:-5}"
WORK="${E09_WORK:-$HERE/scratch/mutation}"
CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O2 -Wall -Wextra -Wpedantic"

rm -rf "$WORK"
mkdir -p "$WORK"

mutate() {
  local name="$1" old="$2" new="$3"
  rm -rf "$WORK/src" "$WORK/fix_$name"
  mkdir -p "$WORK/src" "$WORK/fix_$name"
  cp "$HERE"/kernels/runtime/src/hm_ml5/*.h "$HERE"/kernels/runtime/src/hm_ml5/*.cpp "$WORK/src/"
  python3 - "$WORK/src/hm_ml5_loader.cpp" "$old" "$new" <<'PY'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(path).read()
if old not in s:
    raise SystemExit("mutation anchor not found: " + old)
open(path, "w").write(s.replace(old, new, 1))
PY
  "$CXX" $FLAGS -o "$WORK/test_$name" "$HERE/kernels/runtime/tests/test_ml5_loader.cpp" "$WORK/src/hm_ml5_loader.cpp"
  set +e
  ( ulimit -f 16384; ulimit -v 921600; taskset -c "$CORE" "$WORK/test_$name" "$WORK/fix_$name" ) \
      > "$WORK/$name.log" 2>&1
  local rc=$?
  set -e
  echo "--- mutation $name: exit $rc"
  tail -n 6 "$WORK/$name.log"
  if [ "$rc" -eq 0 ]; then
    echo "MUTATION $name SURVIVED: the harness does not discriminate"
    exit 1
  fi
}

# 1. fetch reads one byte late: descriptors stay valid, fetched bytes do not.
mutate fetch_offset \
  "add_ovf(s.file_off, off, &off)) return ST_ERR_ARITH;" \
  "add_ovf(s.file_off + 1, off, &off)) return ST_ERR_ARITH;"

# 2. row-split span starts one row late: the coverage invariant must catch it.
mutate row_span_offbyone \
  "if (mul_ovf(s_idx, row_bytes, &off) || add_ovf(t.abs_lo, off, &off))" \
  "if (mul_ovf(s_idx + 1, row_bytes, &off) || add_ovf(t.abs_lo, off, &off))"

# 3. column-split stride is wrong: the strided span check must catch it.
mutate col_stride \
  "const uint64_t run_stride = stride[0] * isz;" \
  "const uint64_t run_stride = stride[0] * isz + 2;"

# 4. identical ranges are treated as an overlap: the alias path must still work.
mutate alias_as_overlap \
  "        if (j - k > 1)" \
  "        if (false)"

echo
echo "all mutations were detected"
