#!/usr/bin/env bash
# Reproduce D189: strict host replay (GCC + Clang + Clang ASan/UBSan), broken
# union-mask mutant gate, accounting model. Uses assigned lock 4 / core 4.
set -euo pipefail
cd "$(dirname "$0")"

LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
CORE=4
if [ "${HM_D189_LOCKED:-0}" != "1" ]; then
  if [ ! -e "$LOCK" ]; then
    echo "missing assigned lock file: $LOCK" >&2
    exit 2
  fi
  exec flock -x "$LOCK" taskset -c "$CORE" env HM_D189_LOCKED=1 bash "$0" "$@"
fi

ulimit -S -c 0 || true
fs_cur=$(ulimit -S -f)
if [ "$fs_cur" = "unlimited" ] || [ "$fs_cur" -gt 16384 ]; then
  ulimit -S -f 16384
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
TMP="$PWD/.run-tmp"
rm -rf "$TMP"
mkdir -p "$TMP"
export TMPDIR="$TMP"
trap 'rm -rf "$TMP"' EXIT

CXXFLAGS=(-std=c++20 -O2 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
ASANFLAGS=(-std=c++20 -O1 -DNDEBUG -ffp-contract=off -fno-fast-math \
  -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror)

{
  echo "D189 reproducible command: bash work/d189/run.sh (self-locks limits/4, taskset -c 4)"
  echo "g++: $(g++ --version | head -1)"
  echo "clang++: $(clang++ --version | head -1)"

  echo "=== strict host replay + exhaustive tests: GCC ==="
  g++ "${CXXFLAGS[@]}" test_d189.cpp -o "$TMP/test_gcc"
  "$TMP/test_gcc"

  echo "=== strict host replay + exhaustive tests: Clang ==="
  clang++ "${CXXFLAGS[@]}" test_d189.cpp -o "$TMP/test_clang"
  "$TMP/test_clang"

  echo "=== strict host replay + exhaustive tests: Clang ASan+UBSan ==="
  clang++ "${ASANFLAGS[@]}" test_d189.cpp -o "$TMP/test_asan"
  "$TMP/test_asan"

  echo "=== broken union-mask mutant (must FAIL) ==="
  g++ "${CXXFLAGS[@]}" -DHM_PANEL_HIP_FILE='"w2_panel_224_union_mutant.hip"' \
    test_d189.cpp -o "$TMP/test_mutant"
  set +e
  "$TMP/test_mutant" > "$TMP/mutant.out" 2>&1
  mrc=$?
  set -e
  cat "$TMP/mutant.out"
  echo "MUTANT_EXIT_CODE=$mrc"
  if [ "$mrc" -eq 0 ]; then
    echo "FAIL broken union-mask mutant was not caught"
    exit 1
  fi
  grep -q "FAIL panel vs control" "$TMP/mutant.out"
  echo "PASS broken union-mask mutant rejected with expected bit mismatch"

  echo "=== accounting ==="
  python3 count_loads.py
} > results.txt
echo "D189 PASS; results written to results.txt"
