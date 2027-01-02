#!/usr/bin/env bash
# F14-owned test runner. usage: run_tests.sh <include_dir> <tag>
# <include_dir> is a tree root's runtime/src (or a mutant header directory).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
INC="$1"; TAG="$2"
OUT="$ROOT/out/tests/$TAG"
mkdir -p "$OUT"
cd "$ROOT"
ulimit -f 16384
ulimit -v 921600
CXX=(g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread)
if ! "${CXX[@]}" -I"$INC" "$ROOT/tests/f14_split_bound.cpp" -o "$OUT/f14_split_bound" \
        2>"$OUT/build.log"; then
  echo "tag=$TAG BUILD_FAIL"; head -40 "$OUT/build.log"; exit 2
fi
( cd "$OUT" && taskset -c 8 timeout 600 ./f14_split_bound > "$OUT/stdout" 2>&1 )
rc=$?
echo "tag=$TAG exit=$rc :: $(tail -1 "$OUT/stdout")"
grep -c '^FAIL' "$OUT/stdout" | sed 's/^/tag='"$TAG"' fail_lines=/'
exit "$rc"
