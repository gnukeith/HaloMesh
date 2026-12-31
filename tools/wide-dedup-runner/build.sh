#!/usr/bin/env bash
# HALO-46 dev build + qualification (fedora, gfx1151 offload compile, no GPU required).
set -euo pipefail
cd "$(dirname "$0")"

export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR" build logs

HIPCC="${HIPCC:-/usr/bin/hipcc}"
CXX="${CXX:-g++}"
LLVM_PATH="${LLVM_PATH:-/usr/lib64/rocm/llvm/bin}"
HALO28_REF="${HALO28_REF:-$HOME/.local/share/halomesh/work/HALO-28/build/libhalo28_wide.so}"
HALO26_REF="${HALO26_REF:-$HOME/.local/share/halomesh/work/HALO-26/build/linear.o}"
HALO28_REF_SHA="14e67aa54d417c39b9ccc755bd3f3a4aae5d63c6232d6507029899cc753009e6"
HALO26_REF_SHA="beaf48ac51386d91647fd5b3663cd9e1251e8330d38b439235c9ae4e26a5acb0"

: > logs/build.log
: > logs/qualification.log

step() {
    echo "== $* =="
    echo "== $* ==" >> logs/qualification.log
}

step "pinned verification"
PIN_ARGS=(--pinned-dir pinned)
if [ -f "$HALO28_REF" ]; then PIN_ARGS+=(--halo28-ref "$HALO28_REF"); fi
if [ -f "$HALO26_REF" ]; then PIN_ARGS+=(--halo26-ref "$HALO26_REF"); fi
python3 -I tools/verify_pinned.py "${PIN_ARGS[@]}" 2>&1 | tee logs/pinned_check.log
tee -a logs/qualification.log < logs/pinned_check.log

step "compile host, runner, pinned objects, oracle"
{
    echo "+ $CXX -std=c++20 -O2 -fPIC -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -Isrc -Ipinned/kernels -Ipinned/kernels/include -c src/wide_host.cpp -o build/wide_host.o"
    "$CXX" -std=c++20 -O2 -fPIC -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
        -Isrc -Ipinned/kernels -Ipinned/kernels/include -c src/wide_host.cpp -o build/wide_host.o
    echo "+ $HIPCC --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -Isrc -Ipinned/halo28 -Ipinned/kernels/include -c src/wide_runner.cpp -o build/wide_runner.o"
    "$HIPCC" --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC \
        -Isrc -Ipinned/halo28 -Ipinned/kernels/include -c src/wide_runner.cpp -o build/wide_runner.o
    echo "+ $HIPCC ... -c pinned/kernels/linear.hip -o build/linear.o"
    "$HIPCC" --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -fvisibility=hidden \
        -Ipinned/kernels/include -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 \
        -DHM_TIER1_EAGER_FUSIONS=1 -c pinned/kernels/linear.hip -o build/linear.o
    echo "+ $HIPCC ... -c pinned/halo28/dedup_wide.hip -o build/dedup_wide.o"
    "$HIPCC" --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -fvisibility=hidden \
        -Ipinned/kernels -Ipinned/kernels/include -Ipinned/halo28 \
        -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 \
        -DHM_TIER1_EAGER_FUSIONS=1 -c pinned/halo28/dedup_wide.hip -o build/dedup_wide.o
    echo "+ $HIPCC ... -c pinned/kernels/ops.hip -o build/ops.o"
    "$HIPCC" --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -fPIC -fvisibility=hidden \
        -Ipinned/kernels/include -DHM_TARGET_ARCH='"gfx1151"' -DHM_TARGET_WGPS=20 \
        -DHM_TIER1_EAGER_FUSIONS=1 -c pinned/kernels/ops.hip -o build/ops.o
    echo "+ $HIPCC --offload-arch=gfx1151 link halo_wide_dedup_runner"
    "$HIPCC" --offload-arch=gfx1151 build/wide_runner.o build/wide_host.o build/linear.o \
        build/dedup_wide.o build/ops.o -lamdhip64 -o build/halo_wide_dedup_runner
    echo "+ $CXX host fixture tests"
    "$CXX" -std=c++20 -O2 -fPIC -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
        -Isrc -Ipinned/kernels -Ipinned/kernels/include tests/test_wide_host.cpp \
        build/wide_host.o -pthread -o build/test_wide_host
    echo "+ $CXX HALO-28 host oracle"
    "$CXX" -O3 -ffp-contract=off -fno-fast-math -std=c++20 -pthread \
        -Ipinned/kernels/include -Ipinned/kernels -Ipinned/halo28 \
        pinned/halo28/wide_dedup_oracle.cpp -o build/wide_dedup_oracle
} 2>&1 | tee -a logs/build.log
echo "BUILD PASS" | tee -a logs/qualification.log

step "host fixtures (wide_host unit tests)"
./build/test_wide_host 2>&1 | tee logs/host_fixtures.log
tail -1 logs/host_fixtures.log | tee -a logs/qualification.log
grep -q "fail=0" logs/host_fixtures.log

step "HALO-28 host oracle"
./build/wide_dedup_oracle 2>&1 | tee logs/oracle.log
tail -1 logs/oracle.log | tee -a logs/qualification.log
grep -q "fail=0" logs/oracle.log

step "checker/tool hashes"
sha256sum tools/check_receipt_schema.py tools/verify_device_code.py tools/verify_pinned.py \
    tools/check_target_kernels.py tools/check_no_cooperative.py tools/audit_isa.py \
    tools/privacy_scan.py tools/memwatch.py tests/test_receipt_schema.py \
    2>&1 | tee logs/checker_hashes.log
tee -a logs/qualification.log < logs/checker_hashes.log

step "validator + tools test suite (synthetic fixture + negative controls)"
python3 -I tests/test_receipt_schema.py 2>&1 | tee logs/schema_tools_tests.log
tail -3 logs/schema_tools_tests.log | tee -a logs/qualification.log
grep -q "^OK$" logs/schema_tools_tests.log

step "ISA audit (runner)"
set +e
{
    PATH="$LLVM_PATH:$PATH" python3 -I tools/audit_isa.py -v gfx1151 build/halo_wide_dedup_runner
    audit_rc=$?
    echo "audit_rc=$audit_rc"
} > logs/isa_audit.log 2>&1
set -e
if [ "${audit_rc:-1}" -ne 0 ]; then
    echo "ERROR: ISA audit failed rc=${audit_rc:-1}" >&2
    exit "${audit_rc:-1}"
fi
tail -2 logs/isa_audit.log | tee -a logs/qualification.log
python3 -I tools/check_target_kernels.py logs/isa_audit.log --section halo_wide_dedup_runner \
    2>&1 | tee logs/target_kernels.log
tee -a logs/qualification.log < logs/target_kernels.log

step "ISA audit (ops.o)"
set +e
{
    PATH="$LLVM_PATH:$PATH" python3 -I tools/audit_isa.py -v gfx1151 build/ops.o
    audit_rc=$?
    echo "audit_rc=$audit_rc"
} > logs/isa_audit_ops.log 2>&1
set -e
if [ "${audit_rc:-1}" -ne 0 ]; then
    echo "ERROR: ISA audit (ops.o) failed rc=${audit_rc:-1}" >&2
    exit "${audit_rc:-1}"
fi
python3 -I tools/check_target_kernels.py logs/isa_audit_ops.log --section ops.o \
    2>&1 | tee logs/target_kernels_ops.log
tee -a logs/qualification.log < logs/target_kernels_ops.log

step "no-cooperative static check"
python3 -I tools/check_no_cooperative.py --object build/dedup_wide.o \
    --source pinned/halo28/dedup_wide.hip 2>&1 | tee logs/check_no_cooperative.log
tee -a logs/qualification.log < logs/check_no_cooperative.log

step "device-code comparison against hash-pinned references"
mkdir -p tmp/refs
if [ -f "$HALO28_REF" ] && [ "$(sha256sum "$HALO28_REF" | cut -d' ' -f1)" = "$HALO28_REF_SHA" ]; then
    cp "$HALO28_REF" tmp/refs/libhalo28_wide.so
    python3 -I tools/verify_device_code.py --label dedup_wide_vs_halo28 \
        --ours build/dedup_wide.o --ref tmp/refs/libhalo28_wide.so \
        --ref-sha256 "$HALO28_REF_SHA" 2>&1 | tee logs/verify_device_dedup_wide.log
    tail -1 logs/verify_device_dedup_wide.log | tee -a logs/qualification.log
else
    echo "ERROR: HALO-28 reference object missing or hash mismatch" >&2
    exit 1
fi
if [ -f "$HALO26_REF" ] && [ "$(sha256sum "$HALO26_REF" | cut -d' ' -f1)" = "$HALO26_REF_SHA" ]; then
    cp "$HALO26_REF" tmp/refs/linear_halo26.o
    python3 -I tools/verify_device_code.py --label linear_vs_halo26 \
        --ours build/linear.o --ref tmp/refs/linear_halo26.o \
        --ref-sha256 "$HALO26_REF_SHA" 2>&1 | tee logs/verify_device_linear.log
    tail -1 logs/verify_device_linear.log | tee -a logs/qualification.log
else
    echo "ERROR: HALO-26 reference object missing or hash mismatch" >&2
    exit 1
fi
rm -rf tmp/refs

step "dry-run receipt + schema check (exit 2 expected)"
set +e
./build/halo_wide_dedup_runner --dry-run --pinned-dir pinned \
    --output build/dry_run_receipt.json 2>&1 | tee logs/dry_run.log
dry_rc=${PIPESTATUS[0]}
set -e
echo "dry_run_rc=$dry_rc" | tee -a logs/dry_run.log
if [ "$dry_rc" -ne 2 ]; then
    echo "ERROR: dry-run must exit 2, got $dry_rc" >&2
    exit 1
fi
python3 -I tools/check_receipt_schema.py --receipt build/dry_run_receipt.json \
    --exit-code 2 --expect-status not_run 2>&1 | tee logs/schema_check_dry_run.log
tee -a logs/qualification.log < logs/schema_check_dry_run.log

step "wrong-arch guard negative control (dev host is not gfx1151)"
set +e
timeout -k 10 30 ./build/halo_wide_dedup_runner --pinned-dir pinned \
    --output build/wrong_arch_receipt.json > logs/wrong_arch.log 2>&1
wa_rc=$?
set -e
echo "wrong_arch_rc=$wa_rc" | tee -a logs/wrong_arch.log
if [ "$wa_rc" -ne 2 ] || ! grep -q "wrong_arch" logs/wrong_arch.log; then
    echo "ERROR: wrong-arch guard test requires a non-gfx1151 dev host (rc=$wa_rc)" >&2
    cat logs/wrong_arch.log >&2
    exit 1
fi
python3 -I tools/check_receipt_schema.py --receipt build/wrong_arch_receipt.json \
    --exit-code 2 --expect-status not_run 2>&1 | tee logs/schema_check_wrong_arch.log
tee -a logs/qualification.log < logs/schema_check_wrong_arch.log

step "tampered-pin fail-closed negative control"
rm -rf tmp/pinned_tamper tmp/tamper_receipt.json
cp -r pinned tmp/pinned_tamper
printf '\n// tampered\n' >> tmp/pinned_tamper/halo28/dedup_wide.hip
set +e
./build/halo_wide_dedup_runner --pinned-dir tmp/pinned_tamper \
    --output tmp/tamper_receipt.json > logs/tamper_pin.log 2>&1
tp_rc=$?
set -e
echo "tamper_rc=$tp_rc" | tee -a logs/tamper_pin.log
if [ "$tp_rc" -ne 2 ] || [ -e tmp/tamper_receipt.json ] || ! grep -q "SHA-256 mismatch" logs/tamper_pin.log; then
    echo "ERROR: tampered pin was not rejected fail-closed" >&2
    cat logs/tamper_pin.log >&2
    exit 1
fi
set +e
python3 -I tools/verify_pinned.py --pinned-dir tmp/pinned_tamper \
    > logs/tamper_verify_pinned.log 2>&1
vp_rc=$?
set -e
echo "tamper_verify_pinned_rc=$vp_rc" | tee -a logs/tamper_verify_pinned.log
if [ "$vp_rc" -ne 1 ]; then
    echo "ERROR: verify_pinned did not reject tampered pin" >&2
    exit 1
fi
rm -rf tmp/pinned_tamper tmp/tamper_receipt.json

step "artifact hashes"
{
    sha256sum build/halo_wide_dedup_runner build/wide_runner.o build/wide_host.o \
        build/linear.o build/dedup_wide.o build/ops.o build/test_wide_host \
        build/wide_dedup_oracle build/dry_run_receipt.json build/wrong_arch_receipt.json
} 2>&1 | tee logs/artifact_hashes.log

step "privacy scan"
python3 -I tools/privacy_scan.py src tests tools pinned README.md build.sh \
    > logs/privacy_scan.log 2>&1
python3 -I tools/privacy_scan.py logs build >> logs/privacy_scan.log 2>&1
cat logs/privacy_scan.log
tail -2 logs/privacy_scan.log | tee -a logs/qualification.log
if grep -q "PRIVACY SCAN FAIL" logs/privacy_scan.log; then
    echo "ERROR: privacy scan failed" >&2
    exit 1
fi
echo "QUALIFICATION PASS" | tee -a logs/qualification.log
