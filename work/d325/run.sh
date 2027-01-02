#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/8" taskset -c 8 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 8" ]]

# Verify every referenced input manifest before reading.
for d in "$C/compare-v1/d269" "$C/compare-v1/d305" "$C/compare-v1/p10" \
         "$C/pinned/mb4" "$C/pinned/y21" "$C/pinned/y23"; do
    (cd "$d" && sha256sum -c --quiet manifest.sha256)
done
if [[ -f "$HERE/inputs.sha256" ]]; then (cd "$C" && sha256sum -c --quiet "$HERE/inputs.sha256"); fi
if [[ -f "$HERE/local.sha256" ]]; then sha256sum -c --quiet "$HERE/local.sha256"; fi

b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT

# Real-type conversion probe: unpatched expression must be rejected by both compilers.
: > "$b/typecheck.txt"
for cc in g++ clang++; do
    "$cc" --version | sed -n '1p' >> "$b/typecheck.txt"
    if "$cc" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
        -ffp-contract=off "$HERE/type_probe.cpp" -o "$b/probe-$cc" > "$b/probe-$cc.log" 2>&1; then
        echo "UNEXPECTED PASS type_probe $cc" >> "$b/typecheck.txt"
        exit 1
    else
        echo "EXPECTED REJECT type_probe $cc: $(sed -n '1p' "$b/probe-$cc.log" | sed "s|$HERE/||g")" >> "$b/typecheck.txt"
    fi
    "$cc" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
        -ffp-contract=off "$HERE/type_probe_ok.cpp" -o "$b/probe_ok-$cc"
    "$b/probe_ok-$cc"
    echo "OK type_probe_ok $cc" >> "$b/typecheck.txt"
done

# Strongest competitor mb4 arm = pinned y21 candidate + pinned mb4 patch
# (same arm construction as d269; pinned/mb4/candidate alone is base+patch
# and lacks y21's fast merge extraction).
mb4root="$b/mb4root"
cp -a "$C/pinned/y21/candidate" "$mb4root"
(cd "$mb4root" && patch -s -p1 --dry-run --fuzz=0 < "$C/pinned/mb4/candidate.patch" && \
    patch -s -p1 --fuzz=0 < "$C/pinned/mb4/candidate.patch")

for arm in ${D325_ARMS:-orig mb4 y23}; do
    if [[ $arm == mb4 ]]; then
        D325_MB4_ROOT="$mb4root" python3 -B extract.py "$arm" "$b/$arm" >/dev/null
    else
        python3 -B extract.py "$arm" "$b/$arm" >/dev/null
    fi
    root="$C/pinned/$arm/candidate"
    [[ $arm == orig ]] && root="$C/pinned/y21/candidate"
    [[ $arm == mb4 ]] && root="$mb4root"
    for cc in g++ clang++; do
        "$cc" --version | sed -n '1p' > "$b/$arm-$cc.ver"
        "$cc" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
            -ffp-contract=off -pthread \
            -I"$b/$arm" -I"$root/runtime/src" -I"$root/runtime/include" -I"$root/include" \
            -I"$root/hip" -I"$root/transport/include" \
            "$HERE/d325.cpp" -o "$b/d325-$arm-$cc"
        timeout 120s stdbuf -oL "$b/d325-$arm-$cc" "$arm" > "$b/$arm-$cc.out"
    done
    norm() {
        sed -E -e 's/wall= *[0-9]+us/wall=Xus/g' "$1"
    }
    diff -u <(norm "$b/$arm-g++.out") <(norm "$b/$arm-clang++.out")
    {
        echo "# arm=$arm built: $(cat "$b/$arm-g++.ver") / $(cat "$b/$arm-clang++.ver")"
        echo "# typecheck:"
        cat "$b/typecheck.txt"
        echo "# g++ and clang++ normalized logs identical"
        norm "$b/$arm-g++.out"
    } > "$HERE/results-$arm.txt"
    echo "== arm=$arm g++/clang++ identical"
    grep -E '^(CASE|DIRECT|digest=)' "$HERE/results-$arm.txt" | tail -5
done

if [[ -f "$HERE/inputs.sha256" ]]; then (cd "$C" && sha256sum -c --quiet "$HERE/inputs.sha256"); fi
if [[ -f "$HERE/local.sha256" ]]; then sha256sum -c --quiet "$HERE/local.sha256"; fi
echo COMPLETE
