#!/bin/bash
# ma9 - reproducible verification of the y15 greedy-tail repair.
#   bash run.sh            (takes the assigned lock and core 8 itself)
#   bash run.sh locked     (already inside the exclusive flock)
# No HIP, no Cargo, no network, no tracked edits, one job, one core.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD

C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Y=$C/pinned/y15
OUT=$PWD/out
GEN=$OUT/gen
GENC=$OUT/gen_cand
STUB=$OUT/stub

if [[ ${1-} != locked ]]; then
    exec flock -x "$C/limits/8" taskset -c 8 bash "$0" locked
fi

rm -rf "$OUT"
mkdir -p "$OUT" "$GEN" "$GENC" "$STUB/hip"

echo "== 1. pin verification =="
(
    cd "$Y"
    echo '36720ebf973c3f4928f37eba54cf39ebaaadac22d57611278b6f8a2ffe23e24f  manifest.sha256
72cb19904aed030b5fc130c5d597c27e60a2ba211ac7015294c1422edea883f6  candidate.patch' | sha256sum -c -
    diff <(find base candidate candidate.patch -type f | sort) <(cut -c67- manifest.sha256 | sort)
    sha256sum --quiet --strict -c manifest.sha256
    echo "manifest entries: $(wc -l < manifest.sha256)"
)

echo "== 2. rebuild the repaired tree and the incremental patch =="
python3 make_repair.py "$Y" "$OUT"
cp "$OUT/repair.patch" "$PWD/repair.patch"

echo "== 3. the patch reproduces the repaired tree from the candidate =="
cp -R "$Y/candidate" "$OUT/apply"
( cd "$OUT/apply" && patch -p1 --fuzz=0 < "$OUT/repair.patch" >/dev/null )
diff -r "$OUT/apply" "$OUT/repaired" && echo "apply reproduces repaired tree byte for byte"
rm -rf "$OUT/apply"

echo "== 4. host syntax gate (declaration-only accelerator stand-ins, not a HIP build) =="
cat > "$STUB/hip/hip_runtime.h" <<'STUBHDR'
using hipStream_t=void*;
using hipEvent_t=void*;
using hipError_t=int;
enum {hipSuccess,hipHostMallocCoherent,hipMemcpyDeviceToHost,hipMemcpyDeviceToDevice,hipMemcpyHostToDevice};
int hipFree(...),hipGetLastError(),hipHostMalloc(...),hipMalloc(...),hipMemGetInfo(...),
    hipMemcpy(...),hipMemcpyAsync(...),hipMemsetAsync(...),hipStreamSynchronize(...),
    hipEventRecord(...),hipEventSynchronize(...),hipEventCreate(...),hipEventDestroy(...),
    hipEventCreateWithFlags(...),hipDeviceSynchronize(...),hipHostRegister(...),hipHostUnregister(...);
STUBHDR
syntax() {
    local d=$1; shift
    g++ -std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -O3 -DNDEBUG \
        -I"$STUB" -I"$d/runtime/src" -I"$d/include" -I"$d/runtime/include" \
        -I"$d/transport/include" -fsyntax-only "$@"
}
expect_error() {
    local d=$1 want=$2; shift 2
    if syntax "$d" "$@" > "$OUT/syntax.log" 2>&1; then
        echo "FAIL: expected a compile error containing '$want'"; exit 1
    fi
    grep -m1 -F "$want" "$OUT/syntax.log" | sed 's@^.*runtime/src/@@'
}
syntax "$Y/base" "$Y/base/runtime/src/dspine2.cpp"
echo "base dspine2.cpp: OK"
syntax "$Y/base" "$Y/base/runtime/src/collectives.cpp"
echo "base collectives.cpp: OK"
expect_error "$Y/candidate" 'Dspine2GreedyHeadView' "$Y/candidate/runtime/src/dspine2.cpp"
echo "candidate: compile failure 1 reproduced (nested namespace)"
cp -R "$Y/candidate" "$OUT/half"
awk '/^--- a\/runtime\/src\/runtime_internal.hpp$/{f=1} /^--- a\/runtime\/src\/runtime_ops.hip$/{f=0} f' \
    "$OUT/repair.patch" > "$OUT/half.patch"
( cd "$OUT/half" && patch -p1 --fuzz=0 < "$OUT/half.patch" >/dev/null )
expect_error "$OUT/half" 'ran_mask' "$OUT/half/runtime/src/dspine2.cpp"
echo "candidate + compile fix 1 only: compile failure 2 reproduced (use before declaration)"
rm -rf "$OUT/half" "$OUT/half.patch"
syntax "$OUT/repaired" "$OUT/repaired/runtime/src/dspine2.cpp"
syntax "$OUT/repaired" "$OUT/repaired/runtime/src/collectives.cpp"
echo "repaired dspine2.cpp + collectives.cpp: OK"

echo "== 5. real-caller host tests against the repaired tree =="
python3 harness/extract.py "$OUT/repaired" "$GEN/real_hmrt.inc" "$GEN/extract.sha256"
g++ -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off -O2 -DNDEBUG \
    -I harness -I "$GEN" -I "$OUT/repaired/runtime/src" harness/tests.cpp \
    -o "$OUT/tests_repaired" -pthread
( ulimit -v 665600 -s 512; "$OUT/tests_repaired" ) | tee "$OUT/tests_repaired.out"

echo "== 6. negative control: same harness against the unrepaired candidate =="
python3 harness/extract.py "$Y/candidate" "$GENC/real_hmrt.inc" "$GENC/extract.sha256"
g++ -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off -O2 -DNDEBUG \
    -I harness -I "$GENC" -I "$Y/candidate/runtime/src" harness/tests.cpp \
    -o "$OUT/tests_candidate" -pthread
set +e
( ulimit -v 665600 -s 512; "$OUT/tests_candidate" depths ) > "$OUT/tests_candidate.out" 2>&1
CAND_RC=$?
set -e
cat "$OUT/tests_candidate.out"
if [[ $CAND_RC -eq 0 ]]; then
    echo "FAIL: the negative control passed, the harness does not discriminate"; exit 1
fi
echo "negative control failed as required (rc=$CAND_RC)"

echo "== 6a. the candidate must also fail the other repaired-path controls =="
for t in zero status cancel streams; do
    set +e
    ( ulimit -v 665600 -s 512; timeout 60 "$OUT/tests_candidate" "$t" ) \
        > "$OUT/tests_candidate_$t.out" 2>&1
    RC=$?
    set -e
    if [[ $RC -eq 0 ]]; then
        echo "FAIL: the candidate passed control $t"; exit 1
    fi
    echo "candidate fails control $t (rc=$RC)"
done

echo "== 6b. the repair must not move the sampled path =="
( ulimit -v 665600 -s 512; "$OUT/tests_candidate" sampled ) > "$OUT/tests_candidate_sampled.out" 2>&1
A=$(sed -n 's/.*drafts=\([0-9]*\)\/.*/\1/p' "$OUT/tests_repaired.out" | tail -1)
B=$(sed -n 's/.*drafts=\([0-9]*\)\/.*/\1/p' "$OUT/tests_candidate_sampled.out" | tail -1)
if [[ -z "$A" || "$A" != "$B" ]]; then
    echo "FAIL: sampled drafts differ (repaired=$A candidate=$B)"; exit 1
fi
echo "sampled draft identical on repaired and candidate: $A"

echo "== 7. checksums =="
( cd "$OUT" && sha256sum repair.patch tests_repaired.out tests_candidate.out \
    tests_candidate_sampled.out tests_candidate_zero.out tests_candidate_status.out \
    tests_candidate_cancel.out tests_candidate_streams.out gen/real_hmrt.inc gen/real_ops.inc \
    gen/extract.sha256 gen_cand/extract.sha256 > SHA256SUMS && cat SHA256SUMS )
( cd "$OUT" && sha256sum -c SHA256SUMS >/dev/null && echo "artifact checksums verified" )
sha256sum make_repair.py harness/extract.py harness/env.hpp harness/engine.hpp \
    harness/tests.cpp run.sh PLAN.md > "$OUT/source.sha256"
cat "$OUT/source.sha256"

echo "== 8. clear generated build state =="
rm -rf "$OUT/repaired" "$OUT/stub" "$OUT/tests_repaired" "$OUT/tests_candidate" \
       "$OUT/syntax.log"
echo "done"