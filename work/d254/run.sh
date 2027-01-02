#!/usr/bin/env bash
# D254 reproducible host harness: pinned inputs/manifests, g++/clang++/ASan+UBSan,
# 4 mutation negative controls. Core 3 lock; scratch inside work/d254.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
CYCLE="${CYCLE_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
Q="$CYCLE/compare-v1"
M="$CYCLE/e09/kernels/runtime/src/hm_ml5"
CORE="${CORE:-3}"
LOCK="${LOCK:-$CYCLE/limits/$CORE}"
umask 077
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
WORK="$HERE/scratch"
rm -rf "$WORK"
mkdir -p "$WORK/tmp_gcc" "$WORK/tmp_clang" "$WORK/tmp_asan"
export TMPDIR="$WORK"
trap 'rm -rf "$WORK"' EXIT
job() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
flags=(-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
asan_flags=(-std=c++20 -O1 -g -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror
            -fsanitize=address,undefined -fno-sanitize-recover=all)
incs=(-I"$HERE" -I"$Q/d244" -I"$Q/d185" -I"$Q/d182" -I"$Q/d187" -I"$Q/d204"
      -I"$Q/d207" -I"$Q/e-match" -I"$M")

{
    echo "D254 run: core=$CORE lock=limits/$CORE read-only cycle=$CYCLE"
    for d in d244 d185 d182 d204 d207 d202 d187 e-match e224; do
        (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
    done
    echo "manifests: d244 d185 d182 d204 d207 d202 d187 e-match e224 OK"
    (cd "$CYCLE" && sha256sum -c "$HERE/inputs.sha256")
    echo "inputs: $(wc -l < "$HERE/inputs.sha256") checksums OK"
    echo "g++ version: $(g++ --version | head -n 1)"
    job g++ "${flags[@]}" "${incs[@]}" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_gcc.o"
    job g++ "${flags[@]}" "${incs[@]}" test_d254.cpp "$WORK/loader_gcc.o" -o "$WORK/t_gcc"
    TMPDIR="$WORK/tmp_gcc" job "$WORK/t_gcc"
    echo "clang++ version: $(clang++ --version | head -n 1)"
    job clang++ "${flags[@]}" "${incs[@]}" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_clang.o"
    job clang++ "${flags[@]}" "${incs[@]}" test_d254.cpp "$WORK/loader_clang.o" -o "$WORK/t_clang"
    TMPDIR="$WORK/tmp_clang" job "$WORK/t_clang"
    export ASAN_OPTIONS=quarantine_size_mb=16:detect_leaks=1
    job clang++ "${asan_flags[@]}" "${incs[@]}" -c "$M/hm_ml5_loader.cpp" -o "$WORK/loader_asan.o"
    job clang++ "${asan_flags[@]}" "${incs[@]}" test_d254.cpp "$WORK/loader_asan.o" -o "$WORK/t_asan"
    TMPDIR="$WORK/tmp_asan" job "$WORK/t_asan"
    unset ASAN_OPTIONS
    echo "scratch_kib_after_builds=$(du -sk "$WORK" | awk '{print $1}') (limit 65536)"
} > results.txt

run_mutant() {
    local name="$1" old="$2" new="$3" marker="$4"
    local dir="$WORK/mut"
    rm -rf "$dir"
    mkdir -p "$dir/tmp"
    cp d254_lease_wire.hpp test_d254.cpp ematch_host.hpp "$dir/"
    python3 - "$dir/d254_lease_wire.hpp" "$old" "$new" <<'PY'
import sys
p, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p).read()
if old not in s:
    raise SystemExit("mutation target missing")
open(p, "w").write(s.replace(old, new, 1))
PY
    if ! job g++ "${flags[@]}" -I"$dir" "${incs[@]}" "$dir/test_d254.cpp" \
        "$WORK/loader_gcc.o" -o "$WORK/mut_test" > "$WORK/mut_build.log" 2>&1; then
        echo "mutant build failed: $name" >&2
        cat "$WORK/mut_build.log" >&2
        exit 1
    fi
    if TMPDIR="$dir/tmp" job "$WORK/mut_test" > "$WORK/mut.log" 2>&1; then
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

run_mutant "lease_acquire_off" \
    'const GErr ge = gt_->acquire(rank_, bi, er.expert, l);' \
    'const GErr ge = GErr::Ok;' \
    'rank0 launch'
run_mutant "drain_release_off" \
    'd = join_->drain_step(epoch, stream_err, b, w, post);
        release_leases();' \
    'd = join_->drain_step(epoch, stream_err, b, w, post);' \
    'rank0 drain releases launch lease'
run_mutant "d5_zeroize_busy_off" \
    'if (has_ref(slot)) return GErr::Busy;
        const d207::Err e = loader_.zeroize(slot);' \
    'const d207::Err e = loader_.zeroize(slot);' \
    'd5 zeroize blocked while leased'
run_mutant "d5_stale_accept" \
    'const Lease5* rec = find(l.id);
        if (!rec) return GErr::LeaseInvalid;' \
    'const Lease5* rec = find(l.id);
        if (!rec) return GErr::Ok;' \
    'stale d5 lease rejected'
echo "ALL D254 HOST CHECKS PASS" >> results.txt
