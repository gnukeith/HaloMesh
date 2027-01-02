#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -S -c 0
fs=$(ulimit -Sf); if [[ "$fs" == unlimited || "$fs" -gt 16384 ]]; then ulimit -S -f 16384; fi
here=$(cd "$(dirname "$0")" && pwd); cd "$here"
export TMPDIR="$here" PYTHONDONTWRITEBYTECODE=1
review=${REVIEW_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review}
if [[ ${1:-} != locked ]]; then exec flock -x "$review/cycle/limits/5" taskset -c 5 bash "$here/run.sh" locked; fi
[[ $(taskset -pc $$) == *": 5"* ]]
(cd "$review" && sha256sum --quiet -c "$here/inputs.sha256")
(cd "$review/cycle/pinned/c21" && sha256sum --quiet -c manifest.sha256)
b=$(mktemp -d "$here/.build.XXXXXX"); trap 'rm -rf -- "$b"' EXIT
python3 extract_fence.py "$here" "$review/cycle/pinned/c21/candidate" "$b/fence_fn.inc"
cmp "$b/fence_fn.inc" fence_fn.inc
echo 'fix.patch applies to C21; fence_fn.inc regenerated identical'
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
g++ --version | sed -n '1p'
g++ "${flags[@]}" -I"$b" d323.cpp -o "$b/d323.gpp"
ulimit -S -v 460800
/usr/bin/time -f 'D323_WALL %e s MAX_RSS %M KiB' "$b/d323.gpp" > "$b/gpp.out"
ulimit -S -v unlimited
cmp "$b/gpp.out" results.txt
echo 'd323 g++ output identical to results.txt'
if command -v clang++ >/dev/null 2>&1; then
  clang++ --version | sed -n '1p'
  clang++ "${flags[@]}" -I"$b" d323.cpp -o "$b/d323.clang"
  ulimit -S -v 460800
  "$b/d323.clang" > "$b/clang.out"
  ulimit -S -v unlimited
  cmp "$b/gpp.out" "$b/clang.out"
  echo 'd323 g++/clang++ identical'
fi
"$b/d323.gpp" --bench
echo 'all D323 checks OK'
