#!/bin/bash
# c09 reproducer: build and run the CPU-stub comparison of four variants.
# No HIP, no Cargo, no network, no listening socket. One job, core 9.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
GEN="$ROOT/repro/gen"
BLD="$ROOT/repro/build"
LOGS="$ROOT/repro/logs"
CAP="$ROOT/repro/stderr.cap"
CXX="g++ -std=c++20 -O1 -g0 -w -pthread"
CORE=9

rm -rf "$GEN" "$BLD" "$LOGS"
mkdir -p "$GEN" "$BLD" "$LOGS"
ulimit -f 16384

extract() {  # name srcdir
  mkdir -p "$GEN/$1"
  cp "$2/runtime/src/dist_index.hpp" "$GEN/$1/dist_index.hpp"
  python3 "$ROOT/repro/extract.py" "$1" \
    "$2/runtime/src/forward.cpp" \
    "$2/runtime/src/dist_index.hpp" \
    "$2/runtime/src/schedule.cpp" \
    "$2/runtime/src/runtime_internal.hpp" \
    "$GEN"
}

echo "== extract production text verbatim =="
extract base     "$ROOT/base"
extract c05r2    "$ROOT/t1"
extract c08      "$ROOT/t2"
extract combined "$ROOT/merge"

echo "== compile harness core =="
$CXX -c -I "$ROOT/repro" "$ROOT/repro/sim.cpp" -o "$BLD/sim.o"

echo "== build + run one binary per variant =="
for v in base c05r2 c08 combined; do
  $CXX -c -I "$ROOT/repro" -I "$GEN/$v" "$GEN/$v.cpp" -o "$BLD/$v.o"
  $CXX "$BLD/$v.o" "$BLD/sim.o" -o "$BLD/h_$v"
  taskset -c "$CORE" "$BLD/h_$v" "$CAP" "$v" > "$LOGS/$v.log" || true
  echo "  $v: $(grep -c '^SPEC ' "$LOGS/$v.log") specs, $(grep '^INTRA_FAIL' "$LOGS/$v.log")"
done

echo "== cross-variant comparison =="
python3 "$ROOT/repro/compare.py" "$LOGS" | tee "$ROOT/repro/compare.log"
CMP_RC="${PIPESTATUS[0]}"

echo "== mutation controls =="
python3 "$ROOT/repro/mutants.py" "$ROOT" "$GEN" "$BLD" "$CXX" "$CAP" | tee "$ROOT/repro/mutants.log"
MUT_RC="${PIPESTATUS[0]}"

echo "== artifacts =="
sha256sum "$ROOT/combined.patch" "$ROOT/repro/sim.hpp" "$ROOT/repro/sim.cpp" \
          "$ROOT/repro/extract.py" "$ROOT/repro/compare.py" "$ROOT/repro/mutants.py" \
          "$ROOT/repro/run.sh" || true
echo "compare_rc=$CMP_RC mutants_rc=$MUT_RC"
test "$CMP_RC" -eq 0 && test "$MUT_RC" -eq 0
