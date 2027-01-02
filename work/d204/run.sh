#!/usr/bin/env bash
# D204 reproducible host proof: pinned inputs/manifests, g++/clang++/ASan+UBSan,
# 6 mutation negative controls. Core 4 lock; scratch inside work/d204.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
CYCLE="${CYCLE_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
Q="$CYCLE/compare-v1"
M="$CYCLE/e09/kernels/runtime/src/hm_ml5"
CORE="${CORE:-4}"
LOCK="${LOCK:-$CYCLE/limits/$CORE}"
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
incs=(-I"$HERE" -I"$Q/d185" -I"$Q/d182" -I"$Q/d187" -I"$Q/e224" -I"$M")

{
    echo "D204 run: core=$CORE lock=limits/$CORE read-only cycle=$CYCLE"
    (cd "$Q/d185" && sha256sum -c --quiet manifest.sha256)
    (cd "$Q/d182" && sha256sum -c --quiet manifest.sha256)
    (cd "$Q/d187" && sha256sum -c --quiet manifest.sha256)
    (cd "$Q/e224" && sha256sum -c --quiet manifest.sha256)
    echo "manifests: d185 d182 d187 e224 OK"
    (cd "$CYCLE" && sha256sum -c "$HERE/inputs.sha256")
    echo "g++ version: $(g++ --version | head -n 1)"
    job g++ "${flags[@]}" "${incs[@]}" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_gcc.o"
    job g++ "${flags[@]}" "${incs[@]}" test_d204.cpp "$WORK/loader_gcc.o" -o "$WORK/t_gcc"
    job "$WORK/t_gcc" "$WORK"
    echo "clang++ version: $(clang++ --version | head -n 1)"
    job clang++ "${flags[@]}" "${incs[@]}" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_clang.o"
    job clang++ "${flags[@]}" "${incs[@]}" test_d204.cpp "$WORK/loader_clang.o" -o "$WORK/t_clang"
    job "$WORK/t_clang" "$WORK"
    export ASAN_OPTIONS=quarantine_size_mb=16:detect_leaks=1
    job clang++ "${asan_flags[@]}" "${incs[@]}" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_asan.o"
    job clang++ "${asan_flags[@]}" "${incs[@]}" test_d204.cpp "$WORK/loader_asan.o" -o "$WORK/t_asan"
    job "$WORK/t_asan" "$WORK"
    unset ASAN_OPTIONS
    echo "scratch_kib_after_builds=$(du -sk "$WORK" | awk '{print $1}') (limit 65536)"
} > results.txt

# Mutation negative controls: each mutant must fail with the named marker.
run_mutant() {
    local name="$1" expr="$2" marker="$3"
    local dir="$WORK/mut"
    rm -rf "$dir"
    mkdir -p "$dir"
    cp d204_join.hpp test_d204.cpp "$dir/"
    sed -i "$expr" "$dir/d204_join.hpp"
    if cmp -s d204_join.hpp "$dir/d204_join.hpp"; then
        echo "mutant did not change header: $name" >&2
        exit 1
    fi
    if ! job g++ "${flags[@]}" -I"$dir" -I"$HERE" -I"$Q/d185" -I"$Q/d182" \
        -I"$Q/d187" -I"$Q/e224" -I"$M" "$dir/test_d204.cpp" "$WORK/loader_gcc.o" \
        -o "$WORK/mut_test" > "$WORK/mut_build.log" 2>&1; then
        echo "mutant build failed: $name" >&2
        cat "$WORK/mut_build.log" >&2
        exit 1
    fi
    mkdir -p "$dir/scratch"
    if TMPDIR="$dir/scratch" job "$WORK/mut_test" "$dir/scratch" > "$WORK/mut.log" 2>&1; then
        echo "unexpected mutant pass: $name" >&2
        exit 1
    fi
    local hit
    hit=$(grep -F -- "$marker" "$WORK/mut.log" | head -n 1 || true)
    if [ -z "$hit" ]; then
        echo "mutant failed without marker '$marker': $name" >&2
        head -5 "$WORK/mut.log" >&2
        exit 1
    fi
    echo "MUTANT PASS $name: $hit" >> results.txt
    rm -rf "$dir"
}

run_mutant "arena_digest_off" \
    's/if (d185::get64(arec, 64) != st.digest)/if (false \&\& d185::get64(arec, 64) != st.digest)/' \
    'arena inversion rejected ArenaMismatch'
run_mutant "gen_off" \
    's/if (sl->gen != st.gen) return {JErr::StalePublication, (1u << 24) | s};/if (false) return {JErr::StalePublication, (1u << 24) | s};/' \
    'stale publication rejected'
run_mutant "post_off" \
    's/d.post = check(b, w, 1u, post);/{ (void)b; (void)w; d.post = JStatus{}; (void)post; }/' \
    'post-check stale'
run_mutant "owner_off" \
    's/if (er.rank != r_own || er.local_rec != l_rec) return {JErr::Rank, z};/if (false) return {JErr::Rank, z};/' \
    'wrong-rank owner (er.rank) rejected'
run_mutant "cancel_publishes" \
    's/d.gate = d.oc.status.ok() \&\& d.oc.y_ready \&\& d.post.ok();/d.gate = (d.oc.status.ok() \&\& d.oc.y_ready \&\& d.post.ok()) || d.oc.status.code == hm_w2p::Code::Cancelled;/' \
    'cancel gate false'
run_mutant "table_digest_off" \
    's/if (th.digest != st.digest) return {JErr::DigestMismatch, (1u << 24) | s};/if (false) return {JErr::DigestMismatch, (1u << 24) | s};/' \
    'table inversion rejected DigestMismatch'
echo "ALL D204 HOST CHECKS PASS" >> results.txt
tail -n 12 results.txt
