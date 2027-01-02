#!/bin/bash
set -euo pipefail
umask 077
ulimit -f 16384 -v 819200 -c 0
cd "$(dirname "$0")"
here=$(pwd)
export TMPDIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/d106

# Pin read-only inputs.
(
 cd "$P"
 printf '%s  %s\n' \
  20c86e92bcc395f8022662d3a51c4ee59466aec37f76a78cbc1d7a4f72686374 manifest.sha256 \
  ddac646acdd2629d3966878ba22fe3bc4c626b9bd6ebea0c8d33ca852a62d748 candidate.patch |
  sha256sum -c -
 sha256sum -c manifest.sha256 | awk '/: OK$/ {n++; next} {print} END {print n, "files OK"; exit n != 253}'
)

# Patch only runtime/tests/test_runtime.cpp.
if [ "$(grep -c '^+++ ' d110.patch)" -ne 1 ] ||
   ! grep -qx '+++ b/runtime/tests/test_runtime.cpp' d110.patch; then
  echo 'd110.patch must touch only runtime/tests/test_runtime.cpp' >&2
  exit 1
fi

dir=$(mktemp -d "$PWD/check.XXXXXXXX")
trap 'rm -rf -- "$dir"' EXIT

# Exact reconstruction: base + candidate.patch + d110.patch == candidate + d110.patch.
(
 cd "$dir"
 cp -r "$P/base" rebuilt
 patch -s --fuzz=0 -p1 -d rebuilt < "$P/candidate.patch"
 patch -s --fuzz=0 -p1 -d rebuilt < "$here/d110.patch"
 cp -r "$P/candidate" patched
 patch -s --fuzz=0 -p1 -d patched < "$here/d110.patch"
 diff -qr rebuilt patched
 changed=$(diff -qr "$P/candidate" rebuilt || true)
 [ "$(printf '%s\n' "$changed" | wc -l)" -eq 1 ]
 printf '%s\n' "$changed" | grep -q 'runtime/tests/test_runtime.cpp differ$'
 echo 'exact reconstruction OK (base + candidate.patch + d110.patch == candidate + d110.patch)'
 echo 'only runtime/tests/test_runtime.cpp differs from pinned candidate'
)

# Extract exact source from the fully patched tree.
mkdir "$dir/gen"
python3 extract.py "$dir/rebuilt" "$dir/gen" | tee "$dir/extract.log"

CXXFLAGS=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
          -fvisibility=hidden -I"$dir/gen" -I"$dir/rebuilt/include")

for compiler in g++ clang++; do
  "$compiler" --version | head -n1
  taskset -c 9 "$compiler" "${CXXFLAGS[@]}" check.cpp -o "$dir/check_${compiler}"
  taskset -c 9 "$dir/check_${compiler}"
done

# Mutation negative controls: permanent test block must fail each mutant.
python3 - "$dir/gen/prod.inc" "$dir/gen" <<'PY'
from pathlib import Path
import sys
src = Path(sys.argv[1]).read_text()
out = Path(sys.argv[2])
floor = "    if (double(f) > target) f = std::nextafterf(f, 0.0f);\n"
assert src.count(floor) == 1
nearest = src.replace(floor, "")
(out / "prod_nearest.inc").write_text(nearest)
equality = src.replace("double(f) > target", "double(f) >= target")
assert equality != src
(out / "prod_equality.inc").write_text(equality)
assert src.count("return HM_ENGINE_E_INVALID;") == 7
error = src.replace("return HM_ENGINE_E_INVALID;", "return HM_ENGINE_OK;")
(out / "prod_errorprop.inc").write_text(error)
assert src.count("    return HM_ENGINE_OK;\n") == 1
okprop = src.replace("    return HM_ENGINE_OK;\n", "    return HM_ENGINE_E_INVALID;\n")
(out / "prod_okprop.inc").write_text(okprop)
PY

for mutant in nearest equality errorprop okprop; do
  taskset -c 9 g++ "${CXXFLAGS[@]}" -DPROD_FILE="\"prod_${mutant}.inc\"" \
    check.cpp -o "$dir/check_$mutant"
  if taskset -c 9 "$dir/check_$mutant" >"$dir/$mutant.log" 2>&1; then
    echo "MUTANT SURVIVED: $mutant" >&2
    exit 1
  fi
  printf 'MUTANT KILLED %-8s: ' "$mutant"
  head -n1 "$dir/$mutant.log"
done

echo 'd110 tests passed: baseline g++/clang++, nearest/equality/errorprop/okprop mutants killed'
