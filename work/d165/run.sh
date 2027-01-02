#!/usr/bin/env bash
# d165 MF6 observation challenge: build MF2/MF6 trees, run matrix + oracle + mutations + bench.
set -uo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V="$C/compare-v1"
LOCK="$C/limits/4"
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror"
cd "$W"
export TMPDIR="$W/scratch" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p build logs out scratch
run() { flock -x "$LOCK" taskset -c 4 "$@"; }

rm -rf build out logs
mkdir -p build out logs scratch
echo "== inputs =="
for d in "$C/pinned/f15" "$V"/{a110,mf2,mf3,mf6c,d140}; do
  (cd "$d" && sha256sum --quiet --strict -c manifest.sha256 >/dev/null 2>&1) &&
    echo "  $(basename "$d") manifest OK" || echo "  $(basename "$d") manifest FAILED"
done

echo "== build both real trees =="
for t in mf2 mf6; do
  python3 extract.py "src/${t}tree" "build/${t}_inc" > "logs/extract_${t}.log" || exit 1
  run g++ $CXXFLAGS -I "src/${t}tree/runtime/src" -I "build/${t}_inc" -o "build/host_${t}" host.cpp \
      > "logs/build_${t}.log" 2>&1 || { echo "build $t FAILED"; cat "logs/build_${t}.log"; exit 1; }
  echo "  host_${t} built"
done

CASES=(
"normal|normal|-1||"
"spec1|spec1|-1||"
"spec4|spec4|-1||"
"split|split|-1||"
"split_mixed|split_mixed|-1||"
"split_throw|split_throw|93||"
"plain|plain|-1||"
"plain3|plain3|-1||"
"mixed|mixed|-1||"
"mixed_decode_throw|mixed_decode_throw|5||"
"mixed_prefill_throw|mixed|12||"
"prefill|prefill|-1||"
"prefill_plain|prefill_plain|-1||"
"prefill_throw|prefill_throw|0||"
"refuse_spec|refuse_spec|5||"
"refuse_plain|refuse_plain|1||"
"refuse_prefill|refuse_prefill|0||"
"cancel|cancel|-1||"
"cancel_throw|cancel_throw|1||"
"cancel_emit|cancel_emit|-1||"
"malformed_slot|malformed_slot|-1||"
"malformed_oob|malformed_oob|-1||"
"malformed_slot_throw|malformed_slot|5||"
"malformed_plain|malformed_plain|-1||"
"malformed_prefill|malformed_prefill|-1||"
"overflow_cap|overflow_cap|-1||"
"manygens|manygens|-1||"
"manygens_prefill|manygens_prefill|-1||"
"dup_slot|dup_slot|-1||"
"dup_slot_throw|dup_slot_throw|6||"
"reentry_throw|reentry_throw|6||"
"reentry_orphan|reentry_orphan|-1||"
"reentry_orphan_split|reentry_orphan_split|-1||"
"reentry_prefill_throw|reentry_prefill_throw|0||"
"reentry_plain_throw|reentry_plain_throw|1||"
"nocb_spec|nocb_spec|-1||"
"nocb_prefill|nocb_prefill|-1||"
"append_throw0|append_throw|-1|0|"
"append_throw5|append_throw|-1|5|"
"tok_throw|tok_throw|-1||0"
"throw_early|throw_early|0||"
"throw_mid|throw_mid|6||"
)

echo "== matrix: ${#CASES[@]} cases x 2 trees =="
for tree in mf2 mf6; do
  for row in "${CASES[@]}"; do
    IFS='|' read -r label mode fault app tok <<< "$row"
    out="out/$tree/$label"; mkdir -p "$out"
    env_args=(env -u APPEND_FAULT -u TOK_FAULT)
    [ -n "$app" ] && env_args+=("APPEND_FAULT=$app")
    [ -n "$tok" ] && env_args+=("TOK_FAULT=$tok")
    "${env_args[@]}" flock -x "$LOCK" taskset -c 4 "build/host_${tree}" "$mode" "$fault" "$out" \
        > "$out/host.json" 2> "logs/host_${tree}_${label}.err"
    python3 oracle.py "$out/capture" "$out/final" "$out/host.json" --json "$out/oracle.json" \
        > "logs/oracle_${tree}_${label}.log"
  done
done
python3 summarize.py > logs/summarize.txt
sumrc=$?
tail -60 logs/summarize.txt
echo "summarize rc=$sumrc"

echo "== pinpoint mutations =="
python3 mutate.py > logs/mutations.txt
mutrc=$?
cat logs/mutations.txt

echo "== overhead (5 reps/tree, core 4) =="
: > logs/bench.jsonl
for rep in 1 2 3 4 5; do
  for tree in mf2 mf6; do
    run "build/host_${tree}" bench -1 out 2>/dev/null | sed "s/^/{\"tree\":\"${tree}\",\"rep\":${rep},\"raw\":/; s/$/}/" >> logs/bench.jsonl
  done
done
python3 - <<'PY' > logs/bench_summary.txt
import json, statistics as st
rows=[json.loads(l) for l in open("logs/bench.jsonl")]
# unwrap nested raw due sed: lines look {"tree":..,"raw":{...}} (sed wraps whole json)
rows=[{"tree":r["tree"],"rep":r["rep"], **(r["raw"] if isinstance(r.get("raw"),dict) else {})} for r in rows]
for kind in ("step","emit"):
    for on in (0,1):
        d={}
        for r in rows:
            if r.get("kind")==kind and r.get("on")==on:
                d.setdefault(r["tree"],[]).append(r)
        for tree in ("mf2","mf6"):
            xs=d.get(tree,[])
            if kind=="step": vals=[x["ns_step"] for x in xs]; per="ns/step"
            else: vals=[x["ns_tok"] for x in xs]; per="ns/token"
            if vals: print(f"{kind} on={on} {tree}: median {st.median(vals):.2f} {per} min {min(vals):.2f} max {max(vals):.2f} (n={len(vals)})")
def med(kind,on,tree,key):
    v=[r[key] for r in rows if r.get("kind")==kind and r.get("on")==on and r.get("tree")==tree]
    return st.median(v) if v else float("nan")
for kind,key in (("step","ns_step"),("emit","ns_tok")):
    for on in (0,1):
        a=med(kind,on,"mf2",key); b=med(kind,on,"mf6",key)
        print(f"delta {kind} on={on} mf6-mf2 median = {b-a:+.2f} ({100*(b-a)/a:+.2f}%)")
PY
cat logs/bench_summary.txt

echo "== checksums =="
sha256sum PLAN.md extract.py host.cpp oracle.py mutate.py summarize.py run.sh \
          > logs/checksums.txt
cat logs/checksums.txt
if [ "$sumrc" -ne 0 ] || [ "$mutrc" -ne 0 ]; then exit 1; fi
exit 0
