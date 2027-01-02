set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
Y=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y22
r="$Y/candidate"
s="$r/runtime/src"
d="$HERE/../cand_dspine2.cpp"
b="$Y/base/runtime/src/dspine2.cpp"
t="$r/runtime/tests/test_runtime.cpp"
sed -n '624,814p' "$b" > base.inc
sed -n '24,69p;325,625p' "$d" > candidate.inc
awk '/^\/\/ Return the first row that needs generic filtering/{p=1} /^hm_engine_status_t dspine2_init_caches/{p=0} p' "$d" >> candidate.inc
sed -n '33,67p' "$b" > old_gather.inc
sed -n '12,19p;1000,1076p' "$s/spec.cpp" > ngram.inc
sed -n '25,34p' "$t" > check.inc
sed -n '3588,3593p' "$r/transport/src/rdma_fabric.cpp" > peek.inc
sed -n '7313,7763p' "$t" > tests.inc
for v in base candidate; do
 {
 cat <<'BODY'
hm_engine_status_t through_pack(Engine &e, const Dspine2Batch &batch, bool greedy, uint64_t step) {
    const uint32_t bs=batch.size, rows=batch.rows(), active_streams=bs;
    hm_engine_status_t st=HM_ENGINE_OK;
    Dspine2DraftBudget *budget=nullptr;
BODY
 if [[ $v == base ]]; then sed -n '1747,1750p;1787,1953p' "$b"
 else sed -n '2112,2115p;2152,2320p' "$d"; fi
 cat <<'BODY'
    for(unsigned i=0;i<bs;++i) CHECK(prev_toks.tok[i]==e.slot_seq[batch.slots[i].slot]->pending_drafts[0]);
    pack_count = compact_total;
    tail_count = tail_id_count;
    mask_after = active_mask;
    return HM_ENGINE_OK;
}
BODY
 } > "$v"_pack.inc
done
flags=(-std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -DNDEBUG -fstack-usage -ffunction-sections -I"$s" -I"$r/runtime/include" -I"$r/include" -I"$r/transport/include" -I"$r/transport/src")
if [[ "$1" == san ]]; then flags+=(-O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
else flags+=(-O3); fi
compiler=$2
source context.sh
/usr/bin/time -f 'compile RSS=%M KiB' "$compiler" "${flags[@]}" -c "$s/math.cpp" -o math.o
/usr/bin/time -f 'compile RSS=%M KiB' "$compiler" "${flags[@]}" -c check.cpp -o check.o
"$compiler" "${flags[@]}" math.o check.o context.o sizes.o -Wl,--gc-sections,--wrap=explicit_bzero,--wrap=_Znwm -o run
grep -m8 -E "^(\./)?(candidate|base).inc:.*merge_topk" check.su
du -sh .
