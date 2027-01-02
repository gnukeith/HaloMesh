#!/usr/bin/env bash
# d98 bounded CPU extraction for HeadProjection logits pointer review.
# Does not compile HIP device code, link the engine, or modify engine sources.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if ! ulimit -f 16384 2>/dev/null; then
  cur=$(ulimit -Sf)
  if [ "$cur" = "unlimited" ] || [ "$cur" -gt 16384 ]; then
    echo "refusing: inherited file limit $cur exceeds 16384 KiB"; exit 1
  fi
  echo "ulimit: inherited file limit ${cur} KiB <= 16384 KiB"
fi

INC="-I tree/kernels/runtime/src -I tree/kernels/runtime/include -I tree/kernels/include -I tree/kernels/transport/include -I repro"
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
RUN="taskset -c 2 timeout 120"

mkdir -p out/base out/candidate out/preinit out/mutant out/obj/candidate out/obj/preinit out/obj/mutant
awk '/^struct HeadProjection \{/{f=1} f{print} f&&/^};/{exit}' \
  /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src/forward.cpp \
  > out/base/head_projection.inc
awk '/^struct HeadProjection \{/{f=1} f{print} f&&/^};/{exit}' \
  tree/kernels/runtime/src/forward.cpp > out/candidate/head_projection.inc
sed 's/const float \*logits = nullptr;/const float *logits;/' \
  out/candidate/head_projection.inc > out/preinit/head_projection.inc
awk '
  /^struct HeadProjection \{/{f=1}
  f{print}
  f && !done && /hm_engine_status_t load\(unsigned row/ {inload=1}
  f && inload && !done && /step_profile::StageScope prof/ {
    print "        if (::probe::inject_early_ok) return HM_ENGINE_OK;"
    done=1
  }
  f && /^};/{exit}
' out/candidate/head_projection.inc > out/mutant/head_projection.inc

echo "== compile stubs =="
$RUN g++ $CXXFLAGS $INC -c repro/stubs.cpp -o out/obj/stubs.o

echo "== candidate: initialized pointers, -Werror =="
$RUN g++ $CXXFLAGS -DHAS_INIT=1 $INC -I out/candidate -c repro/extract_main.cpp -o out/obj/candidate/main.o
echo "candidate_rc=0 warnings=0"

echo "== preinit: patched minus init-logits, -Werror (negative control) =="
set +e
$RUN g++ $CXXFLAGS -DHAS_INIT=0 $INC -I out/preinit -c repro/extract_main.cpp -o /dev/null > out/preinit_warn.log 2>&1
pre_rc=$?
set -e
echo "preinit_Werror_rc=$pre_rc"
grep -c "may be used uninitialized" out/preinit_warn.log
if [ "$pre_rc" -eq 0 ]; then echo "expected compiler warning"; exit 1; fi
if [ "$(grep -c "may be used uninitialized" out/preinit_warn.log)" -ne 3 ]; then
  echo "expected warnings at prepare/sample/site3"; cat out/preinit_warn.log; exit 1
fi

echo "== build runnable binaries (warnings retained; not suppressed) =="
$RUN g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fno-fast-math -ffp-contract=off \
  -DHAS_INIT=0 $INC -I out/preinit -c repro/extract_main.cpp -o out/obj/preinit/main.o \
  2> out/preinit_compile.log
$RUN g++ $CXXFLAGS -DHAS_INIT=1 $INC -I out/mutant -c repro/extract_main.cpp \
  -o out/obj/mutant/main.o
for v in candidate preinit mutant; do
  $RUN g++ -pthread out/obj/$v/main.o out/obj/stubs.o -o out/${v}_bin
done

for m in partition range prepare site3 atomicity load; do
  echo "== candidate ${m} =="
  $RUN ./out/candidate_bin "$m" > "out/candidate_${m}.log" 2>&1
  cat "out/candidate_${m}.log"
  echo "== preinit ${m} (parity, warnings not errors) =="
  $RUN ./out/preinit_bin "$m" > "out/preinit_${m}.log" 2>&1
  diff -u "out/candidate_${m}.log" "out/preinit_${m}.log"
  echo "PARITY_OK ${m}"
done

echo "== mutant early-OK load: sample/site3 null behavior =="
$RUN ./out/mutant_bin mutant | tee out/mutant_early_ok.log
echo "== mutant early-OK load: prepare bounded timeout (expect 124 hang) =="
set +e
taskset -c 2 timeout 2 stdbuf -oL ./out/mutant_bin mutant_prepare > out/mutant_prepare.log 2>&1
mp_rc=$?
set -e
echo "mutant_prepare_rc=$mp_rc"
if [ "$mp_rc" -ne 124 ]; then echo "expected prepare hang"; exit 1; fi

echo "== summary =="
echo "candidate warnings=0; preinit warnings=3; parity logs identical; mutant null/hang reproduced"
