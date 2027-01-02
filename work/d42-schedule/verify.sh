#!/usr/bin/env bash
# Reproducible dev-machine host check for LH-DEC38 dedup 65..96 widening.
# Usage:
#   bash verify.sh <cand-c-v7b-src> <spellbreak-c-v2-src> \
#        <cand_c_v8_delta.patch> <spellbreak_c_v3_delta.patch>
# Optional D42_PATCH env overrides the patch path (default: beside this script).
set -euo pipefail
umask 077
ulimit -c 0
export LC_ALL=C

if [ "$#" -ne 4 ]; then
    echo "usage: $0 <cand-c-v7b-src> <spellbreak-c-v2-src> <cand_c_v8_delta.patch> <spellbreak_c_v3_delta.patch>" >&2
    exit 2
fi
V7B_SRC=$1
V2_SRC=$2
V8_DELTA=$3
V3_DELTA=$4
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
PATCH=${D42_PATCH:-"$HERE/d42_schedule_delta_vs_cand_c_v8.patch"}
HOST="$HERE/d42_schedule_host.cpp"
[ -f "$PATCH" ] || { echo "missing patch: $PATCH" >&2; exit 2; }
[ -f "$HOST" ] || { echo "missing host test: $HOST" >&2; exit 2; }

sha256_file() { sha256sum -- "$1" | cut -d' ' -f1; }
check_hash() {
    local file=$1 want=$2 got
    got=$(sha256_file "$file")
    if [ "$got" != "$want" ]; then
        echo "HASH FAIL $file expected=$want got=$got" >&2
        exit 1
    fi
}

# Read-only input pins (files read for this investigation).
check_hash "$V7B_SRC/kernels/hip/grouped.hpp" 61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25
check_hash "$V7B_SRC/kernels/hip/linear.hip" 16a0af62a71f630b67469fcd10e3b31f8e6cf17abe747ba5db5bbc0e14baef59
check_hash "$V7B_SRC/kernels/runtime/src/runtime_internal.hpp" 88416b0a482cfdad7eb248eaa686157ce4248f3cb74e1bca85688413375b2e87
check_hash "$V7B_SRC/kernels/runtime/src/forward.cpp" 7b773c1d7311b7cd4238cd2fb42ae16328249ba3139fe8f2e25509968cef5259
check_hash "$V7B_SRC/kernels/runtime/src/workspace.cpp" 893c5c605646301117e6b9c3f1c6370e3b05fd5407010db1bb1e3b5c68497c2d
check_hash "$V7B_SRC/kernels/tests/test_v10.cpp" c339c0a542472f716d251b52788669f2ee36d1c0a3ea060e3cbaac9d1ca8124d

check_hash "$V2_SRC/kernels/hip/grouped.hpp" 61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25
check_hash "$V2_SRC/kernels/hip/linear.hip" 7c391655f1042e430cbcb7c40be446d3a098d0a16dfff47cbb7c53f9ada0b1b5
check_hash "$V2_SRC/kernels/runtime/src/runtime_internal.hpp" e2e398ca92cba3e3ad414d114a595536759fc8dc7a083b6f2e488f057c03f7a0
check_hash "$V2_SRC/kernels/runtime/src/forward.cpp" 4b6fa34699cf8bfe20f90b881496b1979e77b48d5b771d462c043bc2d8f4b8d7
check_hash "$V2_SRC/kernels/runtime/src/workspace.cpp" 216f21ebe952c79cf2e0ecb59df9e58124a6049d850282636c704f95026b5dc1
check_hash "$V2_SRC/kernels/tests/test_v10.cpp" c339c0a542472f716d251b52788669f2ee36d1c0a3ea060e3cbaac9d1ca8124d

check_hash "$V8_DELTA" dba5006b7fbe9db67152501baf246c142d74ac5b7f9947cecfeaab845eecb32b
check_hash "$V3_DELTA" 830432a293adb7a47942fa8c393641eee1d1f08f5f7b015f177d2a139fac67dc
echo "PIN SHA256: inputs OK"

TMP=$(mktemp -d /tmp/d42-schedule-verify-XXXXXX)
cleanup() { rm -rf -- "$TMP"; }
trap cleanup EXIT
mkdir -p "$TMP"

cp -a "$V7B_SRC" "$TMP/v8stage"
cp -a "$V2_SRC" "$TMP/v3stage"
( cd "$TMP/v8stage" && git apply --check -C3 --whitespace=error "$V8_DELTA" && \
  git apply -C3 --whitespace=error "$V8_DELTA" )
( cd "$TMP/v3stage" && git apply --check -C3 --whitespace=error "$V3_DELTA" && \
  git apply -C3 --whitespace=error "$V3_DELTA" )

check_stage_base() {
    local s=$1 tag=$2
    case "$tag" in
    v8)
        check_hash "$s/kernels/hip/grouped.hpp" 61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25
        check_hash "$s/kernels/hip/linear.hip" d9f3d8da85752611da77bfbe4f81159935b48e4a86efbba917f945b79ab0df8a
        check_hash "$s/kernels/runtime/src/runtime_internal.hpp" aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c
        check_hash "$s/kernels/runtime/src/forward.cpp" 49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718
        check_hash "$s/kernels/runtime/src/workspace.cpp" 1b8cbb2e84d23e250fb5dc643b5ba3cde90ba335b58b263058cbe5e816ae1119
        check_hash "$s/kernels/tests/test_v10.cpp" c339c0a542472f716d251b52788669f2ee36d1c0a3ea060e3cbaac9d1ca8124d
        ;;
    v3)
        check_hash "$s/kernels/hip/grouped.hpp" 61d81dac553af09c2d5c27ab3f94a4638face87310514d7942997d65a4901c25
        check_hash "$s/kernels/hip/linear.hip" 8004c7ac7e9590ce5ad2270ba847c56cc1fd4c05ba41adf76dba4f1d1c8b6150
        check_hash "$s/kernels/runtime/src/runtime_internal.hpp" fc7bddf26931433d968ef61f78043659660db00dba026496a5b48a953f51a3f9
        check_hash "$s/kernels/runtime/src/forward.cpp" d44b8918bb14420c3f28c9693ef0e7cfe3c8e2973693b2c702dddeb72183386a
        check_hash "$s/kernels/runtime/src/workspace.cpp" 216f21ebe952c79cf2e0ecb59df9e58124a6049d850282636c704f95026b5dc1
        check_hash "$s/kernels/tests/test_v10.cpp" c339c0a542472f716d251b52788669f2ee36d1c0a3ea060e3cbaac9d1ca8124d
        ;;
    esac
}
check_stage_base "$TMP/v8stage" v8
check_stage_base "$TMP/v3stage" v3
echo "STAGE BASE SHA256: v8/v3 OK"

for tag in v8 v3; do
    cp -a "$TMP/${tag}stage" "$TMP/${tag}cand"
    ( cd "$TMP/${tag}cand" && \
      git apply --check -C3 --whitespace=error "$PATCH" && \
      git apply -C3 --whitespace=error "$PATCH" && \
      git apply --check -R -C3 --whitespace=error "$PATCH" )
    changed=$({ diff -rq "$TMP/${tag}stage" "$TMP/${tag}cand" || true; } | \
        sed -n 's/^Files .* and \(.*\) differ$/\1/p' | sed "s#^$TMP/${tag}cand/##" | sort)
    want=$(printf '%s\n' \
        kernels/hip/grouped.hpp \
        kernels/hip/linear.hip \
        kernels/runtime/src/forward.cpp \
        kernels/runtime/src/runtime_internal.hpp \
        kernels/runtime/src/workspace.cpp \
        kernels/tests/test_v10.cpp | sort)
    if [ "$changed" != "$want" ]; then
        echo "CHANGED FILE SET FAIL for $tag:" >&2
        printf 'got:\n%s\nwant:\n%s\n' "$changed" "$want" >&2
        exit 1
    fi
done
echo "PATCH ALGEBRA: applies cleanly forward+reverse to v8 and v3; 6 files changed"

require_contains() {
    local file=$1 text=$2
    grep -Fq -- "$text" "$file" || { echo "CONTRACT FAIL $file missing: $text" >&2; return 1; }
}
require_count() {
    local file=$1 text=$2 count=$3 got
    got=$(grep -Fc -- "$text" "$file" || true)
    [ "$got" -eq "$count" ] || { echo "CONTRACT FAIL $file count($text)=$got expected $count" >&2; return 1; }
}
check_contract() {
    local s=$1
    require_contains "$s/kernels/hip/grouped.hpp" "m <= 64 ? sizeof(DecodeSchedule<64>)" &&
    require_contains "$s/kernels/hip/grouped.hpp" ": sizeof(DecodeSchedule<96>);" &&
    require_contains "$s/kernels/hip/linear.hip" "if (!m || m > 96 || !topk || topk > 8 || experts < topk || experts > 512 ||" &&
    require_contains "$s/kernels/hip/linear.hip" "if constexpr (Limit == 64 || Limit == 96) {" &&
    require_count "$s/kernels/hip/linear.hip" "if constexpr (Limit == 64 || Limit == 96) {" 2 &&
    require_contains "$s/kernels/hip/linear.hip" "consume.template operator()<64>();" &&
    require_contains "$s/kernels/hip/linear.hip" "consume.template operator()<80>();" &&
    require_contains "$s/kernels/hip/linear.hip" "(Size == 96 && Limit == 96));" &&
    require_count "$s/kernels/hip/linear.hip" "if constexpr (Size == 64 || Size == 96)" 2 &&
    require_contains "$s/kernels/hip/linear.hip" "constexpr unsigned limit = Size == 96 ? 96 : 64;" &&
    require_contains "$s/kernels/hip/linear.hip" "Size == 16 ? 256 : Size == 64 ? 512 : 1024;" &&
    require_contains "$s/kernels/hip/linear.hip" "(Size == 16 ? 256 : Size == 64 ? 512 : 1024), 0, stream(c)" &&
    require_contains "$s/kernels/hip/linear.hip" "if (p.m <= 64) return run.template operator()<3, 64, 64>();" &&
    require_contains "$s/kernels/hip/linear.hip" "return run.template operator()<3, 96, 96>();" &&
    require_contains "$s/kernels/hip/linear.hip" "return run.template operator()<16, 96, 96>();" &&
    require_contains "$s/kernels/runtime/src/runtime_internal.hpp" "constexpr uint32_t kDedupChunkRows = 64;" &&
    require_contains "$s/kernels/runtime/src/runtime_internal.hpp" "constexpr uint32_t kDedupWideRows = 96;" &&
    require_contains "$s/kernels/runtime/src/runtime_internal.hpp" "static_assert(kDedupWideRows > kDedupChunkRows" &&
    require_contains "$s/kernels/runtime/src/runtime_internal.hpp" "uint32_t shortlist = 4096, grouped_min = 65;" &&
    require_contains "$s/kernels/runtime/src/forward.cpp" "const bool wide_dedup = e.plan.spec_verify && !e.plan.n_image_rows &&" &&
    require_contains "$s/kernels/runtime/src/forward.cpp" "slice.offset == 0 && slice.original > kDedupChunkRows &&" &&
    require_contains "$s/kernels/runtime/src/forward.cpp" "slice.original <= kDedupWideRows;" &&
    require_contains "$s/kernels/runtime/src/forward.cpp" "if (slice.original >= e.grouped_min && !wide_dedup) {" &&
    require_contains "$s/kernels/runtime/src/forward.cpp" "auto tile = slice.tile(r0, wide_dedup ? kDedupWideRows : kDedupChunkRows);" &&
    require_contains "$s/kernels/runtime/src/workspace.cpp" "kDedupWideRows,kHidden,kMoeInter/3,kExperts,kTopK);" &&
    require_contains "$s/kernels/runtime/src/workspace.cpp" "kDedupChunkRows,kHidden,kMoeInter/3,kMtpExperts,kMtpTopK);" &&
    require_contains "$s/kernels/tests/test_v10.cpp" "!bytes(65, 32, 32, 8, 8)" &&
    require_contains "$s/kernels/tests/test_v10.cpp" "!bytes(96, 65536, 65536, 512, 8) || bytes(97, 32, 32, 8, 8)"
}
check_contract "$TMP/v8cand"
check_contract "$TMP/v3cand"
echo "SOURCE CONTRACT: v8/v3 patched lines OK"

# Compiler/test matrix: one core, warnings as errors, sanitizer flags.
run_gcc() {
    local stage=$1
    local out=$TMP/gcc_$stage
    taskset -c 13 g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic \
        -fno-fast-math -ffp-contract=off \
        -I "$TMP/${stage}cand/kernels/hip" -I "$TMP/${stage}cand/kernels/include" \
        "$HOST" -o "$out"
    /usr/bin/time -f '%M' -o "$out.rss" taskset -c 13 "$out" | tee "$out.log"
    grep -Fq 'failures=0' "$out.log"
    local rss; rss=$(cat "$out.rss")
    [ "$rss" -le 245760 ] || { echo "RSS FAIL gcc $stage: $rss KiB > 240 MiB" >&2; exit 1; }
    echo "GCC -O2 -Werror $stage: PASS rss_kib=$rss"
}
run_clang() {
    local stage=$1 opt=$2
    local out=$TMP/clang_${opt}_${stage}
    taskset -c 13 clang++ -std=c++20 "$opt" -g -Wall -Wextra -Werror -Wpedantic \
        -fno-fast-math -ffp-contract=off \
        -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
        -I "$TMP/${stage}cand/kernels/hip" -I "$TMP/${stage}cand/kernels/include" \
        "$HOST" -o "$out"
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        /usr/bin/time -f '%M' -o "$out.rss" taskset -c 13 "$out" | tee "$out.log"
    grep -Fq 'failures=0' "$out.log"
    local rss; rss=$(cat "$out.rss")
    [ "$rss" -le 245760 ] || { echo "RSS FAIL clang $stage: $rss KiB > 240 MiB" >&2; exit 1; }
    echo "CLANG $opt ASan+UBSan+LSan $stage: PASS rss_kib=$rss"
}
for stage in v8 v3; do
    run_gcc "$stage"
    run_clang "$stage" -O1
    run_clang "$stage" -O2
done

# Mutations: prove the checks reject real breakage (all edits in temp copies).
echo "MUTATION CHECKS:"
cp -a "$TMP/v8cand" "$TMP/v8mut_sched"
sed -i 's/: m <= 64 ? sizeof(DecodeSchedule<64>)/: m <= 96 ? sizeof(DecodeSchedule<64>)/' \
    "$TMP/v8mut_sched/kernels/hip/grouped.hpp"
if taskset -c 13 g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off \
    -I "$TMP/v8mut_sched/kernels/hip" -I "$TMP/v8mut_sched/kernels/include" \
    "$HOST" -o "$TMP/mut_sched" && taskset -c 13 "$TMP/mut_sched" > "$TMP/mut_sched.log" 2>&1; then
    echo "MUTATION FAIL: schedule_bytes mutation survived" >&2; exit 1
fi
grep -Fq 'schedule_bytes(65)' "$TMP/mut_sched.log" || { echo "MUTATION FAIL: wrong schedule diagnostic" >&2; exit 1; }
echo "  schedule_bytes(65..96) -> <64> caught"

cp "$HOST" "$TMP/host_mut_order.cpp"
sed -i 's/Limit == 96 ? 6 : Limit == 64 ? 4 : 2/Limit == 96 ? 4 : Limit == 64 ? 4 : 2/' \
    "$TMP/host_mut_order.cpp"
if taskset -c 13 g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off \
    -I "$TMP/v8cand/kernels/hip" -I "$TMP/v8cand/kernels/include" \
    "$TMP/host_mut_order.cpp" -o "$TMP/mut_order" && taskset -c 13 "$TMP/mut_order" > "$TMP/mut_order.log" 2>&1; then
    echo "MUTATION FAIL: Limit=96 slab mutation survived" >&2; exit 1
fi
echo "  Limit=96 slabs<64,80> dropped caught"

cp "$HOST" "$TMP/host_mut_dispatch.cpp"
sed -i 's/wide_dedup = spec_verify \&\& !image_rows \&\& offset == 0 \&\&/wide_dedup = false \&\& spec_verify \&\& !image_rows \&\& offset == 0 \&\&/' \
    "$TMP/host_mut_dispatch.cpp"
if taskset -c 13 g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off \
    -I "$TMP/v8cand/kernels/hip" -I "$TMP/v8cand/kernels/include" \
    "$TMP/host_mut_dispatch.cpp" -o "$TMP/mut_dispatch" && taskset -c 13 "$TMP/mut_dispatch" > "$TMP/mut_dispatch.log" 2>&1; then
    echo "MUTATION FAIL: wide dispatch mutation survived" >&2; exit 1
fi
echo "  spec-verify 65..96 dispatch disabled caught"

if taskset -c 13 g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off \
    -DD42_MUTATION_VALIDATE_WIDE \
    -I "$TMP/v8cand/kernels/hip" -I "$TMP/v8cand/kernels/include" \
    "$HOST" -o "$TMP/mut_validate" && taskset -c 13 "$TMP/mut_validate" > "$TMP/mut_validate.log" 2>&1; then
    echo "MUTATION FAIL: m<=64 validation mutation survived" >&2; exit 1
fi
echo "  m>64 scratch rejection caught"

cp -a "$TMP/v8cand" "$TMP/v8mut_contract"
sed -i 's/m > 96 || !topk/m > 64 || !topk/' "$TMP/v8mut_contract/kernels/hip/linear.hip"
if check_contract "$TMP/v8mut_contract" > "$TMP/mut_contract.log" 2>&1; then
    echo "MUTATION FAIL: contract mutation survived" >&2; exit 1
fi
echo "  scratch m>96 contract mutation caught"

echo "ALL D42 HOST CHECKS PASS"
echo "PATCH SHA256: $(sha256_file "$PATCH")"
echo "HOST TEST SHA256: $(sha256_file "$HOST")"
