#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0 -f 16384
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
job() { flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0 taskset -c 0 "$@"; }
w=$(mktemp -d "$PWD/.run.XXXXXX")
trap 'rm -rf "$w"' EXIT
flags=(-std=c++20 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)

# deterministic ledger + parity (gcc, clang, ASan/UBSan)
for cc in g++ clang++; do
    "$cc" --version | head -n 1
    job "$cc" "${flags[@]}" -O3 -DNDEBUG test.cpp -o "$w/check_$cc"
    job "$w/check_$cc" > "$w/out_$cc" 2> "$w/err_$cc"
    tail -n 1 "$w/out_$cc"
done
diff -q "$w/out_g++" "$w/out_clang++"
export ASAN_OPTIONS=quarantine_size_mb=16
job clang++ "${flags[@]}" -O1 -fsanitize=address,undefined -fno-sanitize-recover=all \
    test.cpp -o "$w/check_asan"
job "$w/check_asan" > "$w/out_asan" 2> "$w/err_asan"
tail -n 1 "$w/out_asan"
diff -q "$w/out_g++" "$w/out_asan"
echo "clang/asan ledger identical to gcc"

# deliberate mutants over real consumer source
cp w2_desc.hip test.cpp "$w/"
mutate() {
    name=$1 expect=$2; shift 2
    cp w2_desc.hip "$w/w2_desc.hip"
    python3 - "$w/w2_desc.hip" "$@" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
pairs=sys.argv[2:]
for i in range(0,len(pairs),2):
    old,new=pairs[i],pairs[i+1]
    assert old in s, old
    s=s.replace(old,new)
open(p,'w').write(s)
PY
    job g++ "${flags[@]}" -Wno-unused-parameter -Wno-unused-variable -O2 -DNDEBUG "$w/test.cpp" -o "$w/check_mut"
    if job "$w/check_mut" >"$w/mut.log" 2>&1; then
        echo "unexpected mutant pass $name" >&2; exit 1
    fi
    line=$(grep -F "$expect" "$w/mut.log" | head -n 1)
    echo "MUTANT $name: $line"
    echo "MUTANT $name: $line" >> "$w/muts"
}
mutate hash_off   'FAIL stale mask consumer desc' \
    'if (hh != h.hash) bad |= desc_err;' ';'
mutate magic_off  'FAIL magic desc' \
    'h.magic != kMagic || ' ''
mutate gap_fadd   'tag=gap_witness' \
    'sum[0] = __fadd_rn(sum[0], 0.0f);
            sum[1] = __fadd_rn(sum[1], 0.0f);' ';' \
    'sum[0] = __fadd_rn(sum[0], 0.0f);
        sum[1] = __fadd_rn(sum[1], 0.0f);' ';'
mutate dead_act   'FAIL dead act activity' \
    'if (!zero_act(act + size_t(sa) * 32u)) dact_bad[w] = true;' ';'
mutate dead_asc   'FAIL dead asc scale' \
    'if (!asc_ok(asc[sa])) dasc_bad[w] = true;' ';'
mutate load_flag  'FAIL load flag scale' \
    'if (dead_asc || load_bad) bad |= scale;' 'if (dead_asc) bad |= scale;'

cat "$w/out_g++" > results.txt
{
  echo "clang++ + clang ASan/UBSan: same ledger/PASS as gcc"
  cat "$w/muts"
} >> results.txt
echo "wrote results.txt"
