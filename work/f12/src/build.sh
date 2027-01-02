#!/bin/bash
# F12 build + run. One job, core 8, bounded file size. No HIP, no device.
set -uo pipefail
cd "$(dirname "$0")/.."
ulimit -f 16384
CXX="g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread"
mkdir -p out

build_suite() { # <tag> <incdir>
  for t in test_spec_telemetry test_spec_telemetry_f10 review_regression; do
    $CXX -I"$2" base/$t.cpp -o out/$1_$t 2>out/$1_$t.buildlog || { echo "BUILD_FAIL $1 $t"; head -30 out/$1_$t.buildlog; }
  done
}

run_suite() { # <tag>
  for t in test_spec_telemetry test_spec_telemetry_f10 review_regression; do
    [ -x out/$1_$t ] || continue
    taskset -c 8 ./out/$1_$t out/$1_$t.frames > out/$1_$t.stdout 2>&1
    echo "$1/$t exit=$? :: $(tail -1 out/$1_$t.stdout)"
  done
}

build_suite base base
build_suite patched patched
run_suite base
run_suite patched

# f12 delivery test against the patched tree (real TokenSink slice).
$CXX -Ipatched -Iinc -Isrc \
  -DF12_SINK_DECL_INC='"../gen/patched_sink_decl.inc"' \
  -DF12_SINK_EMIT_INC='"../gen/patched_sink_emit.inc"' \
  src/f12_delivery.cpp -o out/f12_delivery 2>out/f12_delivery.buildlog || { echo BUILD_FAIL f12_delivery; head -40 out/f12_delivery.buildlog; }
[ -x out/f12_delivery ] && { taskset -c 8 ./out/f12_delivery > out/f12_delivery.stdout 2>&1; echo "f12_delivery exit=$? :: $(tail -1 out/f12_delivery.stdout)"; }

# Negative controls: the same test with a deliberately wrong replay must fail.
for bug in F12_BUG_NO_EXCLUDE F12_BUG_SUPPRESSED_AS_ACCEPTED F12_BUG_UNATTEMPTED_AS_ACCEPTED; do
  $CXX -Ipatched -Iinc -Isrc -D$bug \
    -DF12_SINK_DECL_INC='"../gen/patched_sink_decl.inc"' \
    -DF12_SINK_EMIT_INC='"../gen/patched_sink_emit.inc"' \
    src/f12_delivery.cpp -o out/f12_delivery_$bug 2>out/f12_delivery_$bug.buildlog || { echo "BUILD_FAIL $bug"; head -20 out/f12_delivery_$bug.buildlog; }
  [ -x out/f12_delivery_$bug ] && { taskset -c 8 ./out/f12_delivery_$bug > out/f12_delivery_$bug.stdout 2>&1; echo "$bug exit=$? :: $(tail -1 out/f12_delivery_$bug.stdout)"; }
done

# Defect demonstration, base tree and patched tree.
$CXX -Ibase -Iinc -Isrc \
  -DF12_SINK_DECL_INC='"../gen/base_sink_decl.inc"' \
  -DF12_SINK_EMIT_INC='"../gen/base_sink_emit.inc"' \
  src/f12_defect.cpp -o out/f12_defect_base 2>out/f12_defect_base.buildlog || { echo BUILD_FAIL f12_defect_base; head -30 out/f12_defect_base.buildlog; }
[ -x out/f12_defect_base ] && { taskset -c 8 ./out/f12_defect_base > out/f12_defect_base.stdout 2>&1; echo "f12_defect_base exit=$?"; cat out/f12_defect_base.stdout; }

$CXX -Ipatched -Iinc -Isrc -DF12_HAS_DELIVERY \
  -DF12_SINK_DECL_INC='"../gen/patched_sink_decl.inc"' \
  -DF12_SINK_EMIT_INC='"../gen/patched_sink_emit.inc"' \
  src/f12_defect.cpp -o out/f12_defect_patched 2>out/f12_defect_patched.buildlog || { echo BUILD_FAIL f12_defect_patched; head -30 out/f12_defect_patched.buildlog; }
[ -x out/f12_defect_patched ] && { taskset -c 8 ./out/f12_defect_patched > out/f12_defect_patched.stdout 2>&1; echo "f12_defect_patched exit=$?"; cat out/f12_defect_patched.stdout; }
