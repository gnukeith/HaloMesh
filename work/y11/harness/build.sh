#!/bin/bash
# y11: build every verification artifact and run every gate.
# CPU only, one job, core 5, 800 MiB, file size capped, no network, no HIP.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=src/dspine2.cpp
REFD=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src
B=build
H=harness
rm -rf $B
mkdir -p $B/inc_base $B/inc_shim

# ---- 1. Extract the REAL functions from the patched production source. -------
sed -n '/^void dspine2_merge_topk(/,/^}$/p' $SRC > $B/gen_a.inc
sed -n '/^void dspine2_merge_topk_gathered(/,/^}$/p' $SRC > $B/gen_b.inc
cat $B/gen_a.inc $B/gen_b.inc > $B/inc_base/gen_merge.inc
awk '/^void dspine2_merge_topk\(/{f=1} f{print} f&&/^}$/{exit}' $SRC > $B/gen_a2.inc
awk '/^void dspine2_merge_topk_gathered\(/{f=1} f{print} f&&/^}$/{exit}' $SRC > $B/gen_b2.inc
cmp -s $B/gen_a.inc $B/gen_a2.inc || { echo "EXTRACT MISMATCH a"; exit 1; }
cmp -s $B/gen_b.inc $B/gen_b2.inc || { echo "EXTRACT MISMATCH b"; exit 1; }

# ---- 2. Unmodified pre-patch merge as the differential reference. -----------
#        Only the symbol is renamed; the body is byte-identical to reference-v8.
sed -n '/^void dspine2_merge_topk(/,/^}$/p' $REFD/dspine2.cpp \
  | sed 's/^void dspine2_merge_topk(/void pristine_merge_topk(/' > $B/inc_base/pristine_merge.inc
diff <(sed -n '/^void dspine2_merge_topk(/,/^}$/p' $REFD/dspine2.cpp) \
     <(sed -n '/^void dspine2_merge_topk(/,/^}$/p' $SRC) > $B/merge_delta.diff || true

# A quoted include searches the including file's own directory first, which would
# silently shadow every mutant directory. Keep the generated includes out of $H.
rm -f $H/gen_merge.inc $H/pristine_merge.inc
echo "extract: patched  $(wc -l < $B/inc_base/gen_merge.inc) lines sha256 $(sha256sum < $B/inc_base/gen_merge.inc | cut -c1-16)"
echo "extract: pristine $(wc -l < $B/inc_base/pristine_merge.inc) lines sha256 $(sha256sum < $B/inc_base/pristine_merge.inc | cut -c1-16)"
echo "merge body delta vs reference-v8: $(grep -c '^[<>]' $B/merge_delta.diff) changed lines"

# ---- 3. Shim inputs: real dspine2 + math functions + the verbatim permanent
#         test body from runtime/tests/test_runtime.cpp. ----------------------
D=$B/inc_shim
sed -n '/^inline uint64_t dspine2_mix64(/,/^}$/p' $SRC > $D/gen_dspine2.inc
sed -n '/^void dspine2_merge_topk(/,/^}$/p' $SRC >> $D/gen_dspine2.inc
sed -n '/^void dspine2_merge_topk_gathered(/,/^}$/p' $SRC >> $D/gen_dspine2.inc
sed -n '/^hm_engine_status_t dspine2_select_token(/,/^}$/p' $SRC >> $D/gen_dspine2.inc
sed -n '/^hm_engine_status_t dspine2_pass1_prefix_lengths(/,/^}$/p' $SRC >> $D/gen_dspine2.inc
sed -n '/^void exact_exp_into(/,/^}$/p' $REFD/math.cpp > $D/gen_math.inc
sed -n '/^uint64_t Rng::next()/,/^}$/p' $REFD/math.cpp >> $D/gen_math.inc
sed -n '/^double Rng::uniform01()/,/^}$/p' $REFD/math.cpp >> $D/gen_math.inc
sed -n '/^void build_distribution(/,/^}$/p' $REFD/math.cpp >> $D/gen_math.inc
sed -n '/^uint32_t sample_distribution(/,/^}$/p' $REFD/math.cpp >> $D/gen_math.inc
sed -n '/^static void test_dspine2_pass1_merge_row_skip() {/,/^}$/p' src/test_runtime.cpp > $D/gen_test_fn.inc
for f in gen_dspine2 gen_math gen_test_fn; do
  bal=$(awk '{o+=gsub(/{/,"{");c+=gsub(/}/,"}")}END{print o"/"c}' $D/$f.inc)
  echo "shim input $f: $(wc -l < $D/$f.inc) lines, braces $bal"
done

CXXFLAGS="-std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra"

# ---- 4. Build baseline harness + baseline shim. ------------------------------
taskset -c 5 g++ $CXXFLAGS -I $B/inc_base -o $B/y11_base $H/y11_harness.cpp
taskset -c 5 g++ $CXXFLAGS -I $D -o $B/y11_shim $H/y11_shim.cpp

# ---- 5. Mutants: patched code with one deliberate defect each. The pristine
#         reference is never mutated, so every mutant must fail. --------------
mk() { # name, sed-expr
  mkdir -p $B/inc_$1
  cp $B/inc_base/gen_merge.inc $B/inc_$1/gen_merge.inc
  cp $B/inc_base/pristine_merge.inc $B/inc_$1/pristine_merge.inc
  sed -i "$2" $B/inc_$1/gen_merge.inc
  cmp -s $B/inc_$1/gen_merge.inc $B/inc_base/gen_merge.inc && { echo "MUTANT $1 DID NOT APPLY"; exit 1; }
  taskset -c 5 g++ $CXXFLAGS -I $B/inc_$1 -o $B/y11_mut_$1 $H/y11_harness.cpp
}
mk offbyone 's/>= max_depth) continue;/> max_depth) continue;/'
mk stride    's/ordered, rank_stride);/ordered, 0);/'
mk skipall   's/uint32_t(kDspine2Block) >= max_depth/uint32_t(kDspine2Block) >= 9u/'
mk rankorder 's/size_t(rank) \* stride/(2u - rank) * stride/g'
mk rowindex  's/size_t(r) \* k_out/size_t(r % 3u) * k_out/g'

mkshim() { # name, sed-expr
  mkdir -p $B/shim_$1
  cp $D/gen_dspine2.inc $D/gen_math.inc $D/gen_test_fn.inc $B/shim_$1/
  sed -i "$2" $B/shim_$1/gen_dspine2.inc
  cmp -s $B/shim_$1/gen_dspine2.inc $D/gen_dspine2.inc && { echo "SHIM MUTANT $1 DID NOT APPLY"; exit 1; }
  taskset -c 5 g++ $CXXFLAGS -I $B/shim_$1 -o $B/y11_shim_mut_$1 $H/y11_shim.cpp
}
mkshim offbyone 's/>= max_depth) continue;/> max_depth) continue;/'
mkshim skipall   's/uint32_t(kDspine2Block) >= max_depth/uint32_t(kDspine2Block) >= 9u/'

echo "build ok"
