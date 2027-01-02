#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0 -f 16384
ulimit -v 665600
export TMPDIR="$PWD"
export PYTHONDONTWRITEBYTECODE=1
lockrun() {
    flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9 taskset -c 9 "$@"
}
sha256sum --quiet -c inputs.sha256
d=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf "$d"' EXIT
for compiler in g++ clang++; do
    lockrun "$compiler" --version | head -1
    lockrun "$compiler" -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror \
        -fno-fast-math -ffp-contract=off d192.cpp -o "$d/d192"
    lockrun "$d/d192" --negative > "$d/neg.$compiler.txt"
    cat "$d/neg.$compiler.txt"
    lockrun "$d/d192" > "$d/pos.$compiler.txt"
    cat "$d/pos.$compiler.txt"
done
cmp "$d/pos.g++.txt" "$d/pos.clang++.txt"
cmp "$d/neg.g++.txt" "$d/neg.clang++.txt"
echo "CROSS_COMPILER_IDENTICAL g++=clang++"
lockrun python3 oracle.py
sha256sum --quiet -c inputs.sha256
echo "RUN_OK"
