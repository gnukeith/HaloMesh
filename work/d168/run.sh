#!/bin/bash
# D168 reproducible host test: header audit, mapper/differential/exception/
# corruption tests under g++/clang++/ASan+UBSan, plus five mutation controls.
# Requires CYCLE_ROOT pointing at the read-only parent cycle directory.
# Core 7 lock, one job, scratch inside this folder, no binaries retained.
set -euo pipefail
cd "$(dirname "$0")"
WORK="$PWD"
: "${CYCLE_ROOT:?set CYCLE_ROOT to the read-only parent cycle directory}"
umask 077
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$WORK/scratch"
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
job() { flock -x "$CYCLE_ROOT/limits/7" taskset -c 7 "$@"; }
flags=(-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
asan_flags=(-std=c++20 -O1 -g -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-sanitize-recover=all)

# 1. Verify every read-only input checksum before executing tests.
(cd "$CYCLE_ROOT" && sha256sum -c "$WORK/inputs.sha256" > "$TMPDIR/inputs_check.txt")
input_count=$(wc -l < "$TMPDIR/inputs_check.txt")

{
    echo "D168 run: core=7 lock=limits/7 read-only inputs=checksummed"
    echo "inputs: ${input_count} checksums OK"
    echo "g++ version: $(g++ --version | head -n 1)"
    job python3 check_headers.py --cycle "$CYCLE_ROOT"

    # 2. Ordinary g++ and clang++ builds and host runs (strict FP flags).
    job g++ "${flags[@]}" -I"$CYCLE_ROOT/compare-v1/a139" d168_mapper_test.cpp -o "$TMPDIR/test_gcc"
    job "$TMPDIR/test_gcc"
    job clang++ "${flags[@]}" -I"$CYCLE_ROOT/compare-v1/a139" d168_mapper_test.cpp -o "$TMPDIR/test_clang"
    echo "clang++ version: $(clang++ --version | head -n 1)"
    job "$TMPDIR/test_clang"

    # 3. Sanitizer build/run (Clang ASan+UBSan).
    export ASAN_OPTIONS=quarantine_size_mb=16
    job clang++ "${asan_flags[@]}" -I"$CYCLE_ROOT/compare-v1/a139" d168_mapper_test.cpp -o "$TMPDIR/test_asan"
    job "$TMPDIR/test_asan"
    unset ASAN_OPTIONS
} > results.txt

# 4. Mutation controls: each mutant must fail with the named marker.
mutdir="$TMPDIR/mut"
mkdir -p "$mutdir" "$TMPDIR/mapper_mut"
run_w2_mutant() {
    local name="$1" expr="$2" marker="$3"
    cp "$CYCLE_ROOT/compare-v1/a139/w2.hip" "$mutdir/w2.hip"
    sed -i "$expr" "$mutdir/w2.hip"
    job g++ "${flags[@]}" -I"$mutdir" -I"$CYCLE_ROOT/compare-v1/a139" \
        d168_mapper_test.cpp -o "$TMPDIR/mut_test"
    if job "$TMPDIR/mut_test" > "$TMPDIR/mut.log" 2>&1; then
        echo "unexpected mutant pass: $name" >&2
        exit 1
    fi
    local hit
    hit=$(grep -F -- "$marker" "$TMPDIR/mut.log" | head -n 1 || true)
    if [ -z "$hit" ]; then
        echo "mutant failed without marker '$marker': $name" >&2
        cat "$TMPDIR/mut.log" >&2
        exit 1
    fi
    echo "MUTANT PASS $name: $hit" >> results.txt
}
run_w2_mutant "zero_fill_dead_nibble" \
    's/const uint8_t b = block/const uint8_t b = !live ? 0 : block/' \
    'sign_zero_bit_mismatch'
run_w2_mutant "slot_ignored" \
    's/y\[slot \* N + n\]/y[slot * 0 + n]/' \
    'prod_G75_U2_bit_mismatch'
run_w2_mutant "scale255_dead_skipped" \
    's/if ((sc \& 255) == 255 || (sc >> 8) == 255)/if (masks[a] \&\& ((sc \& 255) == 255 || (sc >> 8) == 255))/' \
    'tag_scale_255_dead'
run_w2_mutant "finish_tree_permuted" \
    's/v\[0\], v\[2\]/v[0], v[1]/;s/v\[1\], v\[3\]/v[2], v[3]/' \
    'bit_mismatch'

# Mapper layout mutation: swap/alter the low-row output nibble of column 0.
cp d168_mapper.hpp d168_mapper_test.cpp "$TMPDIR/mapper_mut/"
sed -i 's/u8((a \& 0x0fu) | ((c \& 0x0fu) << 4))/u8((a \& 0x0fu) | ((c \& 0x0fu) << 4)) ^ 0x10/' \
    "$TMPDIR/mapper_mut/d168_mapper.hpp"
job g++ "${flags[@]}" -I"$CYCLE_ROOT/compare-v1/a139" \
    "$TMPDIR/mapper_mut/d168_mapper_test.cpp" -o "$TMPDIR/mapper_mut_test"
if job "$TMPDIR/mapper_mut_test" > "$TMPDIR/mapper_mut.log" 2>&1; then
    echo "unexpected mapper mutant pass" >&2
    exit 1
fi
mhit=$(grep -F -- 'roundtrip_weight_exact_prod_N1536_K7168_R3' "$TMPDIR/mapper_mut.log" | head -n 1 || true)
if [ -z "$mhit" ]; then
    echo "mapper mutant failed without expected marker" >&2
    cat "$TMPDIR/mapper_mut.log" >&2
    exit 1
fi
echo "MUTANT PASS mapper_nibble_flip: $mhit" >> results.txt
echo "ALL D168 HOST CHECKS PASS" >> results.txt
