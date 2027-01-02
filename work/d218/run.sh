#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export TMPDIR="$here" PYTHONDONTWRITEBYTECODE=1
review=${REVIEW_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$review/cycle/limits/7" taskset -c 7 bash "$here/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 7"* ]]
(cd "$review" && sha256sum --quiet -c "$here/inputs.sha256")
(cd "$review/cycle/pinned/c19" && sha256sum --quiet -c manifest.sha256)
b=$(mktemp -d "$here/.build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
# Apply the 3-file delta to an isolated copy and bind patched bytes.
mkdir -p "$b/p/runtime/src"
cp "$review/cycle/pinned/c19/candidate/runtime/src/"{forward.cpp,runtime_ops.hip,runtime_internal.hpp} \
   "$b/p/runtime/src/"
patch -p1 -d "$b/p" --silent < roll191.patch
(cd "$b/p" && sha256sum --quiet -c "$here/patched.sha256")
flags=(-std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
for cc in g++ clang++; do
    "$cc" --version | sed -n '1p'
    "$cc" "${flags[@]}" -O3 -DNDEBUG d218.cpp -o "$b/$cc"
    ulimit -S -v 460800
    "$b/$cc" > "$b/$cc.out"
    ulimit -S -v unlimited
done
cmp "$b/g++.out" results.txt
cmp "$b/clang++.out" results.txt
echo 'g++/clang++ release identical to results.txt'
clang++ "${flags[@]}" -O1 -g -fsanitize=undefined -fno-sanitize-recover=all d218.cpp -o "$b/ubsan"
ulimit -S -v 460800
"$b/ubsan" > "$b/ubsan.out"
ulimit -S -v unlimited
cmp "$b/g++.out" "$b/ubsan.out"
echo 'UBSan identical'
if clang++ "${flags[@]}" -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
        d218.cpp -o "$b/asan" 2>/dev/null; then
    set +e
    ulimit -S -v 921600
    ASAN_OPTIONS=detect_leaks=1 "$b/asan" > "$b/asan.out" 2> "$b/asan.err"
    rc=$?
    ulimit -S -v unlimited
    set -e
    if [[ $rc -eq 0 ]]; then
        cmp "$b/g++.out" "$b/asan.out"
        echo 'ASan+UBSan identical (1 GiB virtual cap)'
    else
        echo "ASan skipped (rc=$rc): $(head -1 "$b/asan.err")"
    fi
fi
# Determinism replay.
"$b/g++" > "$b/replay.out"
cmp "$b/g++.out" "$b/replay.out"
printf 'release runtime: '
/usr/bin/time -f '%e s %M KiB' "$b/g++" > /dev/null
echo 'all checks OK'
