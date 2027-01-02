#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CYCLE=${CYCLE_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
Q="$CYCLE/compare-v1"
M="$CYCLE/e09/kernels/runtime/src/hm_ml5"
CORE=${CORE:-1}
LOCK="$CYCLE/limits/$CORE"

for d in d204 d185 d182 d198 d207 e-match; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
(cd "$CYCLE" && sha256sum -c --quiet "$HERE/inputs.sha256")

mkdir -p "$HERE/.run"
cleanup() { rm -rf "$HERE/.run" "$HERE/bin_d244_gcc" "$HERE/bin_d244_clang" \
  "$HERE/loader_gcc.o" "$HERE/loader_clang.o"; }
trap cleanup EXIT
export TMPDIR="$HERE/.run"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384

INC="-I$Q/d185 -I$Q/d182 -I$Q/e-match -I$M"
FLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"

run_locked() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== g++ -O3 =="
CXX=${CXX:-g++}
run_locked "$CXX" $FLAGS $INC -c "$M/hm_ml5_loader.cpp" -o "$HERE/loader_gcc.o"
run_locked "$CXX" $FLAGS $INC "$HERE/test_d244.cpp" "$HERE/loader_gcc.o" -o "$HERE/bin_d244_gcc"
run_locked "$HERE/bin_d244_gcc"

if command -v clang++ >/dev/null 2>&1; then
  echo "== clang++ -O3 =="
  run_locked clang++ $FLAGS $INC -c "$M/hm_ml5_loader.cpp" -o "$HERE/loader_clang.o"
  run_locked clang++ $FLAGS $INC "$HERE/test_d244.cpp" "$HERE/loader_clang.o" -o "$HERE/bin_d244_clang"
  run_locked "$HERE/bin_d244_clang"
fi

if command -v clang++ >/dev/null 2>&1; then
  echo "== clang++ ASan+UBSan =="
  run_locked clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math \
    -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all \
    $INC -c "$M/hm_ml5_loader.cpp" -o "$HERE/loader_clang.o"
  run_locked clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math \
    -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all \
    $INC "$HERE/test_d244.cpp" "$HERE/loader_clang.o" -o "$HERE/bin_d244_clang"
  ASAN_OPTIONS=detect_leaks=1 run_locked "$HERE/bin_d244_clang"
fi

echo "== mutation control: lease guard disabled =="
mkdir -p "$HERE/.run/mut"
sed 's/if (gt_->any_lease(keys_)) return GErr::Busy;/if (false) return GErr::Busy;/g' \
  "$HERE/d244_lease.hpp" > "$HERE/.run/mut/d244_lease.hpp"
if ! grep -q "if (false) return GErr::Busy;" "$HERE/.run/mut/d244_lease.hpp"; then
  echo "mutation pattern missing"; exit 2
fi
cp "$HERE/test_d244.cpp" "$HERE/.run/mut/test_d244.cpp"
run_locked g++ $FLAGS -I"$HERE/.run/mut" -I"$HERE" $INC \
  "$HERE/.run/mut/test_d244.cpp" "$HERE/loader_gcc.o" -o "$HERE/bin_d244_clang"
set +e
mut_out=$(run_locked "$HERE/bin_d244_clang" 2>&1)
mut_rc=$?
set -e
if [ "$mut_rc" -ne 0 ] && printf '%s\n' "$mut_out" | grep -q "commit blocked by lane leases"; then
  echo "MUTANT KILLED lease_guard_off (rc=$mut_rc marker=commit blocked by lane leases)"
else
  echo "MUTANT SURVIVED lease_guard_off rc=$mut_rc"; printf '%s\n' "$mut_out"; exit 1
fi
