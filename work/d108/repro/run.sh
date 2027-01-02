#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PINNED=${PINNED:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09/candidate}
FIXED=${FIXED:-$ROOT/candidate}
CXX=${CXX:-g++}
CPU=${CPU:-0}
ulimit -f 16384
ulimit -v 819200
TMP="$ROOT/tmp/repro.$$"
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT
run() { taskset -c "$CPU" "$@"; }
INC=(-I "$FIXED/runtime/src" -I "$FIXED/runtime/include" -I "$FIXED/include" -I "$FIXED/transport/include")

cat > "$TMP/prelude.inc" <<'EOF'
#include "dist_index.hpp"
#include "runtime_internal.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace hmrt;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr); std::exit(1); } } while (0)
EOF
{
  cat "$TMP/prelude.inc"
  sed -n '/^static void test_yoco_boundaries() {/,/^static void test_raw_gather() {/p' \
      "$FIXED/runtime/tests/test_runtime.cpp" | sed '$d'
  printf '%s\n' \
    'int main() {' \
    '    test_yoco_boundaries();' \
    '    test_yoco_adverse();' \
    '    test_dist_index_helpers();' \
    '    std::puts("CPU_BINDINGS_PASS");' \
    '    return 0;' \
    '}'
} > "$TMP/cpu_bindings.cpp"

run "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror "${INC[@]}" \
    "$FIXED/runtime/src/schedule.cpp" "$TMP/cpu_bindings.cpp" -o "$TMP/cpu_bindings"
run "$TMP/cpu_bindings"

cat > "$TMP/begin_probe.cpp" <<'EOF'
#include "runtime_internal.hpp"
#include <cstdio>
int main() {
    bool ok = true;
    for (unsigned end : {4096u, 8192u, 69650u}) {
        std::printf("end=%u", end);
        unsigned prev = 0;
        bool first = true;
        for (int layer : hmrt::kIndexSources) {
            if (layer <= hmrt::kCandidateLayer) continue;
            const unsigned value = hmrt::YocoPlan::begin(unsigned(layer), end);
            std::printf(" L%d=%u", layer, value);
            if (!first && value <= prev) ok = false;
            prev = value;
            first = false;
        }
        std::printf("\n");
    }
    if (!ok) { std::puts("BEGIN_NOT_INCREASING"); return 1; }
    std::puts("BEGIN_INCREASES_WITH_LAYER_DEPTH");
    return 0;
}
EOF
run "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror "${INC[@]}" \
    "$TMP/begin_probe.cpp" -o "$TMP/begin_probe"
run "$TMP/begin_probe"
grep -q "begin() shrinks as the" "$PINNED/runtime/src/schedule.cpp"
if grep -q "shrinks" "$FIXED/runtime/src/schedule.cpp"; then
  echo "fixed comment still says shrinks" >&2
  exit 1
fi
grep -q "nondecreasing as" "$FIXED/runtime/src/schedule.cpp"
echo "COMMENT_DIRECTION_FIXED"

cat > "$TMP/drift_probe.cpp" <<'EOF'
#include "runtime_internal.hpp"
#include <cstdio>
int main() {
    int first = hmrt::kLayers;
    for (int layer : hmrt::kIndexSources)
        if (layer > hmrt::kCandidateLayer && layer < first) first = layer;
    const bool source26 = hmrt::is_index_source(26);
    const bool source24 = hmrt::is_index_source(24);
    std::printf("compact=%d first_compact_source=%d source26=%d source24=%d\n",
                hmrt::kCompactIndexLayer, first, int(source26), int(source24));
    return hmrt::kCompactIndexLayer == first && source26 && !source24 ? 0 : 1;
}
EOF
for kind in base fixed; do
  src="$FIXED"
  [ "$kind" = base ] && src="$PINNED"
  cp -a "$src" "$TMP/drift_$kind"
  sed -i 's/{2, 8, 14, 20, 24, 28, 32, 36}/{2, 8, 14, 20, 26, 28, 32, 36}/' \
      "$TMP/drift_$kind/runtime/src/runtime_internal.hpp"
  grep -q "20, 26, 28, 32, 36" "$TMP/drift_$kind/runtime/src/runtime_internal.hpp"
  run "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror \
      -I "$TMP/drift_$kind/runtime/src" -I "$TMP/drift_$kind/runtime/include" \
      -I "$TMP/drift_$kind/include" -I "$TMP/drift_$kind/transport/include" \
      "$TMP/drift_probe.cpp" -o "$TMP/drift_probe_$kind"
done
if run "$TMP/drift_probe_base"; then
  echo "baseline drift probe unexpectedly matched" >&2
  exit 1
fi
echo "BASELINE_MAP_DRIFT_REPRODUCED"
run "$TMP/drift_probe_fixed"
echo "FIXED_DERIVES_FROM_MAP"

expect_mutation_failure() {
  local name=$1
  local binary=$2
  if run "$binary" >"$TMP/$name.log" 2>&1; then
    echo "mutation control $name unexpectedly passed" >&2
    exit 1
  fi
  echo "MUTATION_CAUGHT $name: $(head -1 "$TMP/$name.log")"
}

mkdir -p "$TMP/mut_late"
cp "$FIXED/runtime/src/schedule.cpp" "$TMP/mut_late/schedule.cpp"
sed -i 's/hi > begin(kCompactIndexLayer, endpoints\[i\])/hi >= begin(kCompactIndexLayer, endpoints[i])/' \
    "$TMP/mut_late/schedule.cpp"
grep -q 'hi >= begin(kCompactIndexLayer' "$TMP/mut_late/schedule.cpp"
run "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror "${INC[@]}" \
    "$TMP/mut_late/schedule.cpp" "$TMP/cpu_bindings.cpp" -o "$TMP/mut_late/test"
expect_mutation_failure late_boundary "$TMP/mut_late/test"

mkdir -p "$TMP/mut_stamp"
cp "$FIXED/runtime/src/dist_index.hpp" "$TMP/mut_stamp/dist_index.hpp"
sed -i 's/frame\[size_t(i) \* sw\] = 0u;/frame[size_t(i) * sw] = 1u;/' \
    "$TMP/mut_stamp/dist_index.hpp"
grep -q 'frame\[size_t(i) \* sw\] = 1u;' "$TMP/mut_stamp/dist_index.hpp"
run "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror -I "$TMP/mut_stamp" "${INC[@]}" \
    "$FIXED/runtime/src/schedule.cpp" "$TMP/cpu_bindings.cpp" -o "$TMP/mut_stamp/test"
expect_mutation_failure status_stamp "$TMP/mut_stamp/test"

mkdir -p "$TMP/mut_blocks"
cp "$FIXED/runtime/src/dist_index.hpp" "$TMP/mut_blocks/dist_index.hpp"
sed -i 's/} else if (ids\[i\] >= valid_count || (i \&\& ids\[i - 1u\] >= ids\[i\])) {/} else if (false \&\& (ids[i] >= valid_count || (i \&\& ids[i - 1u] >= ids[i]))) {/' \
    "$TMP/mut_blocks/dist_index.hpp"
grep -q 'false && (ids\[i\]' "$TMP/mut_blocks/dist_index.hpp"
run "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror -I "$TMP/mut_blocks" "${INC[@]}" \
    "$FIXED/runtime/src/schedule.cpp" "$TMP/cpu_bindings.cpp" -o "$TMP/mut_blocks/test"
expect_mutation_failure block_validation "$TMP/mut_blocks/test"

mkdir -p "$TMP/mut_adverse"
cp "$FIXED/runtime/src/schedule.cpp" "$TMP/mut_adverse/schedule.cpp"
sed -i 's/if (r.kind) { size = 0; return; }/if (r.kind \&\& false) { size = 0; return; }/' \
    "$TMP/mut_adverse/schedule.cpp"
grep -q 'r.kind && false' "$TMP/mut_adverse/schedule.cpp"
run "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror "${INC[@]}" \
    "$TMP/mut_adverse/schedule.cpp" "$TMP/cpu_bindings.cpp" -o "$TMP/mut_adverse/test"
expect_mutation_failure adverse_row_kind "$TMP/mut_adverse/test"

echo "REPRO_OK"
