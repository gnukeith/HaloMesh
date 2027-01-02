#!/bin/bash
# D182 reproducible host test: planner ownership/lifetime/validation/status
# tests under g++/clang++/ASan+UBSan, plus mutation negative controls.
# Requires CYCLE_ROOT pointing at the read-only parent cycle directory.
# Core 0 lock (override CORE), one job, scratch inside this folder, no
# binaries retained.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
: "${CYCLE_ROOT:?set CYCLE_ROOT to the read-only parent cycle directory}"
Q="${Q:-$CYCLE_ROOT/compare-v1}"
M="${M:-$CYCLE_ROOT/e09/kernels/runtime/src/hm_ml5}"
CORE="${CORE:-0}"
LOCK="${LOCK:-$CYCLE_ROOT/limits/$CORE}"
umask 077
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
WORK="$HERE/scratch"
rm -rf "$WORK"
mkdir -p "$WORK"
export TMPDIR="$WORK"
trap 'rm -rf "$WORK"' EXIT
job() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
flags=(-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
asan_flags=(-std=c++20 -O1 -g -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-sanitize-recover=all)

{
    echo "D182 run: core=$CORE lock=limits/$CORE read-only inputs=checksummed"
    (cd "$CYCLE_ROOT" && sha256sum -c "$HERE/inputs.sha256")
    echo "g++ version: $(g++ --version | head -n 1)"
    job g++ "${flags[@]}" -I"$M" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_gcc.o"
    job g++ "${flags[@]}" -I"$M" -I"$Q/e224" test_d182.cpp "$WORK/loader_gcc.o" \
        -o "$WORK/test_gcc"
    job "$WORK/test_gcc"
    echo "clang++ version: $(clang++ --version | head -n 1)"
    job clang++ "${flags[@]}" -I"$M" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_clang.o"
    job clang++ "${flags[@]}" -I"$M" -I"$Q/e224" test_d182.cpp "$WORK/loader_clang.o" \
        -o "$WORK/test_clang"
    job "$WORK/test_clang"
    export ASAN_OPTIONS=quarantine_size_mb=16
    job clang++ "${asan_flags[@]}" -I"$M" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_asan.o"
    job clang++ "${asan_flags[@]}" -I"$M" -I"$Q/e224" test_d182.cpp "$WORK/loader_asan.o" \
        -o "$WORK/test_asan"
    job "$WORK/test_asan"
    unset ASAN_OPTIONS
} > results.txt

# Mutation controls: each mutant must fail with the named marker.
run_mutant() {
    local name="$1" expr="$2" marker="$3"
    local dir="$WORK/mut_$name"
    mkdir -p "$dir"
    cp w2_planner.hpp test_d182.cpp "$dir/"
    sed -i "$expr" "$dir/w2_planner.hpp"
    if ! job g++ "${flags[@]}" -I"$M" -I"$Q/e224" "$dir/test_d182.cpp" \
        "$WORK/loader_gcc.o" -o "$WORK/mut_test" > "$WORK/mut_build.log" 2>&1; then
        echo "mutant build failed: $name" >&2
        cat "$WORK/mut_build.log" >&2
        exit 1
    fi
    if job "$WORK/mut_test" > "$WORK/mut.log" 2>&1; then
        echo "unexpected mutant pass: $name" >&2
        exit 1
    fi
    local hit
    hit=$(grep -F -- "$marker" "$WORK/mut.log" | head -n 1 || true)
    if [ -z "$hit" ]; then
        echo "mutant failed without marker '$marker': $name" >&2
        cat "$WORK/mut.log" >&2
        exit 1
    fi
    echo "MUTANT PASS $name: $hit" >> results.txt
}

run_mutant "header_magic_off" \
    's/if (hm_d168::get32(h) != hm_d168::kMagic) return bad(1u);/if (false) return bad(1u);/' \
    'corrupt header accepted (magic)'
run_mutant "scale255_scan_off" \
    's/if (find_scale255_hmnl(map_tmp_.data(), \&sd))/if (false)/' \
    'invalid scale 255 accepted (HMNL)'
run_mutant "zeroize_noop" \
    's/secure_zero(record(slot), std::size_t(rec_stride_));/;/' \
    'zeroization failed (corrupt slot)'
run_mutant "stale_span_off" \
    's/if (!span_equal(loader.spans\[op.w_idx\], op.w) ||/if ((false \&\& !span_equal(loader.spans[op.w_idx], op.w)) ||/' \
    'stale span accepted (file_off)'
echo "ALL D182 HOST CHECKS PASS" >> results.txt
