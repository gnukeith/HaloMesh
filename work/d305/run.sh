#!/usr/bin/env bash
set -euo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
ulimit -c 0
if ! ulimit -f 16384 2>/dev/null; then ulimit -f 8192 2>/dev/null || true; fi
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/8" taskset -c 8 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 8" ]]
(cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
if [[ -f "$HERE/local.sha256" ]]; then sha256sum --quiet -c "$HERE/local.sha256"; fi
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
# Prove local caller.hpp == pinned D268 caller.hpp + d305 stop/carry/arrival patch.
cp "$C/compare-v1/d268/caller.hpp" "$b/base_caller.hpp"
patch -s "$b/base_caller.hpp" < "$HERE/caller.patch"
cmp "$b/base_caller.hpp" "$HERE/caller.hpp"
CYCLE="$C" python3 -B extract.py "$b"
Y="$C/pinned/y21/candidate"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -pthread -I"$b" -I"$HERE" -I"$Y/runtime/src" -I"$Y/runtime/include" -I"$Y/include"
       -I"$Y/hip" -I"$Y/transport/include")
for cc in g++ clang++; do
    "$cc" --version | sed -n '1p' > "$b/$cc.ver"
    "$cc" "${flags[@]}" "$HERE/d305.cpp" -o "$b/d305-$cc"
    timeout 300s stdbuf -oL "$b/d305-$cc" > "$b/$cc.out"
done
norm() {
    sed -E \
      -e 's/(det_)?digest=[0-9a-f]+/\1digest=H/g' \
      -e 's/-?[0-9]+(\.[0-9]+)?/F/g' "$1"
}
diff -u <(norm "$b/g++.out") <(norm "$b/clang++.out")
{
    echo "# built: $(cat "$b/g++.ver") / $(cat "$b/clang++.ver")"
    cat "$b/g++.out"
} > "$HERE/results.txt"
(cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
if [[ -f "$HERE/local.sha256" ]]; then sha256sum --quiet -c "$HERE/local.sha256"; fi
