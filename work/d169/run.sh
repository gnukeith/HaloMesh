#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0 -f 16384
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
CYCLE=${D169_CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
NEURONS="$CYCLE/neurons"
A139="$CYCLE/compare-v1/a139"
job() { flock -x "$CYCLE/limits/10" taskset -c 10 "$@"; }

# Pinned inputs (root manifest / a139-extra.sha256).
printf '%s  %s\n' \
  d6cd30c28fea815a8cb1e9672eb6c350bb1330e30c78589d93a5281f357093d7 \
  "$NEURONS/src/w1_relu2_fused_v3/w1_relu2_fused_v3_gfx1151.hip" \
  c1a786ce139ae49595a7492fa0f1c135f04fb0bfa332d53e90a4e8efde28d069 \
  "$A139/w2.hip" | sha256sum -c -

work=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$work"' EXIT
cp "$NEURONS/src/w1_relu2_fused_v3/w1_relu2_fused_v3_gfx1151.hip" "$work/"
cp "$A139/w2.hip" "$work/"
chmod u+w "$work"/*.hip
( cd "$work" && patch -p1 < "$OLDPWD/w1v3_union_mask.patch" \
                && patch -p1 < "$OLDPWD/a139_rec_mask.patch" )

flags=(-std=c++20 -D__HIPCC__ -D__AMDGCN_WAVEFRONT_SIZE__=32
       -ffp-contract=off -fno-fast-math -Wall -Wextra
       -Wno-unused-parameter -Wno-unknown-pragmas -Wno-comment -Werror)
incs=(-I"$work" -I"$NEURONS/src/w1_relu2_fused_v3" -I"$OLDPWD" -I"$OLDPWD/mock_hip")

{
g++ --version | head -n 1
job g++ "${flags[@]}" -O2 -DNDEBUG test_d169.cpp "${incs[@]}" -o "$work/check" -lm
job "$work/check"
job g++ "${flags[@]}" -O2 -fsyntax-only hip_syntax.cpp "${incs[@]}"
echo "HIP_SYNTAX mock hip g++ ok (w1 v3 + a139 bridge + d169_hip)"
python3 cost.py
} | tee results.txt

# Negative controls: sed-mutated patched HIP or bridge compile flag; must fail
# with the exact expected line (and must not pass).
mutant() {
    local name=$1 file=$2 expr=$3 arg=$4 want=$5 extra=${6:-}
    local d="$work/mut_$name"
    mkdir -p "$d"
    cp "$work"/*.hip "$d/"
    if [[ -n "$expr" ]]; then sed -i "$expr" "$d/$file"; fi
    job g++ "${flags[@]}" -Wno-unused-variable -O1 -DNDEBUG $extra test_d169.cpp \
        -I"$d" -I"$NEURONS/src/w1_relu2_fused_v3" -I"$OLDPWD" -I"$OLDPWD/mock_hip" \
        -o "$d/check" -lm
    if job "$d/check" "$arg" >"$d/log" 2>&1; then
        echo "unexpected mutant pass $name" >&2
        exit 1
    fi
    grep -F "$want" "$d/log"
    echo "MUTANT_OK $name -> $want"
}
{
mutant force w1_relu2_fused_v3_gfx1151.hip 's/act_word | force_word;/act_word;/' \
    tiny 'FAIL [tiny_parity] W1 union != active|force'
mutant rec w2.hip \
    's/const uint32_t rp = rec ? rec\[slot\] : (uint32_t(slot) | (uint32_t(slot) << 16));/const uint32_t rp = (uint32_t(slot) | (uint32_t(slot) << 16));/' \
    tiny 'FAIL [tiny_parity] W2 valid launch status'
mutant maskslot w2.hip \
    's/const size_t ma = size_t(rz) \* size_t(G) + size_t(g);/const size_t ma = size_t(slot) * size_t(G) + size_t(g);/' \
    tiny 'FAIL [tiny_parity] W2 valid launch status'
mutant preszero w2.hip \
    's/preserve_zero |= mag != 0 \&\& mag < (25u << 23);/preserve_zero |= false;/' \
    denorm 'FAIL [denorm_witness] witness staged +0'
mutant rereound w2.hip '' tiny 'FAIL [tiny_parity] W2 staged vs dense bit mismatch' \
    -DD169_REROUND
mutant deadscale w2.hip \
    's/if ((sc \& 255) == 255 || (sc >> 8) == 255) bad |= scale;/if (masks[ma] \&\& ((sc \& 255) == 255 || (sc >> 8) == 255)) bad |= scale;/' \
    errors 'FAIL [errors] dead scale255 rejected'
} | tee -a results.txt

# Second compiler + ASan/UBSan pass on the hot/tiny/ring/denorm/errors paths.
if command -v clang++ >/dev/null; then
    {
    clang++ --version | head -n 1
    job clang++ "${flags[@]}" -O2 -DNDEBUG test_d169.cpp "${incs[@]}" -o "$work/check_clang" -lm
    job "$work/check_clang"
    export ASAN_OPTIONS=quarantine_size_mb=16
    job clang++ "${flags[@]}" -O1 -fsanitize=address,undefined \
        -fno-sanitize-recover=all test_d169.cpp "${incs[@]}" -o "$work/check_san" -lm
    for t in shapes special tiny denorm errors ring hazard; do
        job "$work/check_san" "$t"
    done
    echo "SAN_PASS shapes special tiny denorm errors ring hazard"
    } | tee -a results.txt
fi
echo "ALL_OK"
