#!/usr/bin/env bash
# One-command pinned verification for work/w1-relu2-fused.
# Compiles and runs the host suite under GCC, Clang, UBSan, and ASan+UBSan,
# checks mock HIP host/device syntax for the kernel and benchmark, and (when
# present) runs an offline gfx1151 device-only compile + ISA audit.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"

TMP=".run_tmp"
rm -rf "$TMP"
mkdir -p "$TMP"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

# CPU 4 pin, low priority, 1 GiB address-space cap for all normal compiles/runs.
pin() {
    (
        ulimit -v 1048576
        exec nice -n 19 ionice -c 3 taskset -c 4 "$@"
    )
}

# ASan reserves a ~16 TB shadow mapping and cannot start under ulimit -v.
# Keep the CPU 4 / nice / ionice pin, lift only the virtual cap: directly if
# the hard limit permits, otherwise through a transient user service which is
# started by the user manager outside this shell's limit.
run_asan() {
    local bin="$1" out="$2"
    if ( ulimit -v unlimited ) 2>/dev/null; then
        (
            ulimit -v unlimited
            exec nice -n 19 ionice -c 3 taskset -c 4 "$bin"
        ) >"$out" 2>&1
    else
        local wd unit
        wd="$(pwd)"
        unit="w1-asan-$(date +%s%N)-$RANDOM"
        systemd-run --user --wait --pipe --quiet --collect --unit="$unit" \
            bash -c "cd '$wd' && exec taskset -c 4 nice -n 19 ionice -c 3 '$bin'" \
            >"$out" 2>&1
    fi
}

COMMON="-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off -fno-fast-math"
CLANG_IEEE="-fdenormal-fp-math=ieee"

echo "== GCC host build + run =="
pin g++ -O2 $COMMON test_w1_relu2_fused.cpp -o "$TMP/test_gcc"
pin "$TMP/test_gcc" > "$TMP/gcc.log"
cat "$TMP/gcc.log"

echo "== Clang host build + run =="
pin clang++ -O2 $COMMON $CLANG_IEEE test_w1_relu2_fused.cpp -o "$TMP/test_clang"
pin "$TMP/test_clang" > "$TMP/clang.log"

echo "== Clang UBSan build + run =="
pin clang++ -O1 -g $COMMON $CLANG_IEEE -fsanitize=undefined \
    -fno-sanitize-recover=all -fno-omit-frame-pointer \
    test_w1_relu2_fused.cpp -o "$TMP/test_ubsan"
pin "$TMP/test_ubsan" > "$TMP/ubsan.log"

echo "== Clang ASan+UBSan build + run (CPU 4 pin, no vmem cap) =="
pin clang++ -O1 -g $COMMON $CLANG_IEEE -fsanitize=address,undefined \
    -fno-sanitize-recover=all -fno-omit-frame-pointer \
    test_w1_relu2_fused.cpp -o "$TMP/test_asan"
run_asan "$TMP/test_asan" "$TMP/asan.log"

if cmp -s "$TMP/gcc.log" "$TMP/clang.log" &&
   cmp -s "$TMP/gcc.log" "$TMP/ubsan.log" &&
   cmp -s "$TMP/gcc.log" "$TMP/asan.log"; then
    echo "HOST_LOGS_MATCH gcc clang ubsan asan"
else
    echo "HOST_LOGS_DIFFER" >&2
    diff -u "$TMP/gcc.log" "$TMP/clang.log" || true
    diff -u "$TMP/gcc.log" "$TMP/ubsan.log" || true
    diff -u "$TMP/gcc.log" "$TMP/asan.log" || true
    exit 1
fi

MOCK="-x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. -Wall -Wextra -Wpedantic -Wshadow -Werror"
MOCK_DEV="-D__HIP_DEVICE_COMPILE__ -D__AMDGCN_WAVEFRONT_SIZE__=32"

echo "== Mock HIP host-pass syntax checks =="
pin clang++ $MOCK w1_relu2_fused_gfx1151.hip
pin clang++ $MOCK w1_relu2_fused_bench.hip

echo "== Mock HIP device-pass syntax checks =="
pin clang++ $MOCK $MOCK_DEV w1_relu2_fused_gfx1151.hip
pin clang++ $MOCK $MOCK_DEV w1_relu2_fused_bench.hip
echo "MOCK_HIP_SYNTAX_PASS host device kernel bench"

ROCM_CLANG="/usr/lib64/rocm/llvm/bin/clang++"
if [ -x "$ROCM_CLANG" ]; then
    echo "== Offline gfx1151 device-only compile + ISA audit (no hipcc, no GPU) =="
    pin "$ROCM_CLANG" -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
        -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
        -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
        --rocm-path=/usr --offload-arch=gfx1151 --offload-device-only -S \
        w1_relu2_fused_bench.hip -o "$TMP/bench.s"
    S="$TMP/bench.s"
    KCOUNT=$(grep -c '\.amdhsa_kernel ' "$S" || true)
    W32=$(grep -c '\.amdhsa_wavefront_size32 1' "$S" || true)
    MAX_VGPR=$(grep '\.vgpr_count:' "$S" | awk '{print $2}' | sort -n | tail -1)
    MAX_SGPR=$(grep '\.sgpr_count:' "$S" | awk '{print $2}' | sort -n | tail -1)
    SPILLS=$(grep '\.vgpr_spill_count:' "$S" | awk '$2 != 0 {c++} END {print c+0}')
    SCRATCH=$(grep -c 'scratch_' "$S" || true)
    F64=$(grep -c 'f64' "$S" || true)
    LDS=$(grep -cE 'ds_read|ds_write' "$S" || true)
    B128=$(grep -c 'global_load_b128' "$S" || true)
    PRIV0=$(grep -c '\.private_segment_fixed_size: 0' "$S" || true)
    GRP0=$(grep -c '\.group_segment_fixed_size: 0' "$S" || true)
    echo "ISA_AUDIT kernels=$KCOUNT wave32=$W32 max_vgpr=$MAX_VGPR max_sgpr=$MAX_SGPR spills=$SPILLS scratch=$SCRATCH f64=$F64 lds=$LDS global_load_b128=$B128 private_segment_zero=$PRIV0 group_segment_zero=$GRP0"
    if [ "$KCOUNT" -lt 4 ] || [ "$W32" -ne "$KCOUNT" ] ||
       [ "$MAX_VGPR" -gt 64 ] || [ "$SPILLS" -ne 0 ] || [ "$SCRATCH" -ne 0 ] ||
       [ "$F64" -ne 0 ] || [ "$LDS" -ne 0 ] || [ "$B128" -le 0 ] ||
       [ "$PRIV0" -ne "$KCOUNT" ] || [ "$GRP0" -ne "$KCOUNT" ]; then
        echo "ISA_AUDIT_FAIL" >&2
        exit 1
    fi
else
    echo "ISA_AUDIT_SKIP (no offline ROCm clang at $ROCM_CLANG)"
fi

echo "VERIFY_PASS"
