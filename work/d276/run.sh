#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -S -c 0 2>/dev/null || ulimit -c 0
fs=$(ulimit -Sf)
if [[ "$fs" == unlimited || "$fs" -gt 16384 ]]; then ulimit -S -f 16384; fi
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
review=${REVIEW_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$review/cycle/limits/0" taskset -c 0 bash "$here/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 0"* ]]
export PYTHONDONTWRITEBYTECODE=1
(cd "$review" && sha256sum --quiet -c "$here/inputs.sha256")
(cd "$review/cycle/pinned/c20" && sha256sum --quiet -c manifest.sha256)
(cd "$review/cycle/compare-v1/c20-launch" && sha256sum --quiet -c manifest.sha256)
(cd "$review/cycle/compare-v1/d252" && sha256sum --quiet -c manifest.sha256)
(cd "$review/cycle/compare-v1/d218" && sha256sum --quiet -c manifest.sha256)
b=$(mktemp -d "$here/.build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
export TMPDIR="$b"
ulimit -S -v unlimited 2>/dev/null || true
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
g++ --version | sed -n '1p'

make_tree() {
    local dir="$1"
    rm -rf -- "$dir"
    cp -a "$review/cycle/pinned/c20/candidate" "$dir"
    (cd "$dir" && patch -p1 --fuzz=0 --no-backup-if-mismatch --silent < "$here/c21.patch" 2> "$b/patch.log")
    if grep -q 'offset\|fuzz' "$b/patch.log"; then
        echo "patch was not zero-offset:"; cat "$b/patch.log"; exit 1
    fi
}

make_tree "$b/tree"
(cd "$b/tree" && sha256sum --quiet -c "$here/patched.sha256")

K="$b/tree"
inc_base=(-I"$K/runtime/include" -I"$K/runtime/src" -I"$K/include" -I"$K/transport/include" -I"$K/hip" -I"$b")
python3 "$K/runtime/tests/extract_split_kv.py" "$b/split_host.inc"
python3 "$K/runtime/tests/extract_attn_batch_launch.py" "$b/attn_batch_launch_host.inc"
g++ "${flags[@]}" "${inc_base[@]}" "$K/runtime/tests/test_split_kv.cpp" -o "$b/g_split"
g++ "${flags[@]}" "${inc_base[@]}" "$K/runtime/tests/test_split_kv_faults.cpp" -o "$b/g_faults"
g++ "${flags[@]}" "${inc_base[@]}" "$K/runtime/tests/test_attn_batch_launch.cpp" -o "$b/g_launch"
if command -v clang++ >/dev/null 2>&1; then
    clang++ --version | sed -n '1p'
    clang++ "${flags[@]}" "${inc_base[@]}" "$K/runtime/tests/test_split_kv.cpp" -o "$b/c_split"
    clang++ "${flags[@]}" "${inc_base[@]}" "$K/runtime/tests/test_split_kv_faults.cpp" -o "$b/c_faults"
    clang++ "${flags[@]}" "${inc_base[@]}" "$K/runtime/tests/test_attn_batch_launch.cpp" -o "$b/c_launch"
fi

ulimit -S -v 460800
{ "$b/g_split"; "$b/g_faults"; /usr/bin/time -f 'g++ launch test wall %e s maxrss %M KiB' "$b/g_launch"; } > "$b/g++.out"
cmp "$b/g++.out" "$here/results.txt"
echo 'g++ release output identical to results.txt'
if [[ -x "$b/c_split" ]]; then
    { "$b/c_split"; "$b/c_faults"; /usr/bin/time -f 'clang++ launch test wall %e s maxrss %M KiB' "$b/c_launch"; } > "$b/clang++.out"
    cmp "$b/g++.out" "$b/clang++.out"
    echo 'g++/clang++ release identical'
fi
ulimit -S -v unlimited

run_mutation() {
    local name="$1" dir="$2"
    local log="$b/mut_$name.log"
    mkdir -p "$b/mutinc_$name"
    python3 "$dir/runtime/tests/extract_attn_batch_launch.py" "$b/mutinc_$name/attn_batch_launch_host.inc"
    local inc=(-I"$dir/runtime/include" -I"$dir/runtime/src" -I"$dir/include" -I"$dir/transport/include" -I"$dir/hip" -I"$b/mutinc_$name")
    g++ "${flags[@]}" "${inc[@]}" "$dir/runtime/tests/test_attn_batch_launch.cpp" -o "$b/mut_$name"
    ulimit -S -v 460800
    set +e
    "$b/mut_$name" --fail-fast > "$log" 2>&1
    local rc=$?
    set -e
    ulimit -S -v unlimited
    [[ $rc -eq 1 ]]
    grep -q '^FAIL .*test_attn_batch_launch.cpp:' "$log"
    ! grep -q 'test_attn_batch_launch: checks=.* PASS' "$log"
    echo "mutation $name caught rc=$rc: $(head -1 "$log")"
}

make_tree "$b/mut_caller"
sed -i '1444s/.*/                (void)st;/' "$b/mut_caller/runtime/src/forward.cpp"
grep -q '^                (void)st;$' "$b/mut_caller/runtime/src/forward.cpp"
run_mutation caller_guard "$b/mut_caller"

make_tree "$b/mut_wrapper"
sed -i '5478s/.*/    return hipGetLastError() == hipSuccess ? HM_ENGINE_OK : HM_ENGINE_OK;/' \
    "$b/mut_wrapper/runtime/src/runtime_ops.hip"
grep -q 'HM_ENGINE_OK : HM_ENGINE_OK' "$b/mut_wrapper/runtime/src/runtime_ops.hip"
run_mutation wrapper_status "$b/mut_wrapper"

echo 'all checks OK'
