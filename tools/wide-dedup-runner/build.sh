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

step "toolchain versions"
{
    echo "+ $HIPCC --version"
    "$HIPCC" --version
} > logs/hipcc_version.log 2>&1
{
    echo "+ $CXX --version"
    "$CXX" --version
} > logs/gxx_version.log 2>&1
{
    echo "+ python3 --version"
    python3 --version
} > logs/python_version.log 2>&1
{
    echo "+ hipconfig --version"
    if command -v hipconfig >/dev/null 2>&1; then hipconfig --version; else echo "hipconfig not found"; fi
} > logs/rocm_version.log 2>&1
{
    echo "== toolchain provenance =="
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "uname: $(uname -srmo)"
    echo "hipcc: $(command -v "$HIPCC" || echo "$HIPCC")"
    "$HIPCC" --version
    echo "gxx: $(command -v "$CXX" || echo "$CXX")"
    "$CXX" --version | head -1
    echo "python: $(python3 --version)"
    echo "rocm_version: $(if command -v hipconfig >/dev/null 2>&1; then hipconfig --version; else echo unknown; fi)"
    echo "target_arch: gfx1151"
    echo "dev_host_gpu_note: fedora dev GPU is gfx1201 (wrong-arch negative control); no gfx1151 device on fedora"
} > logs/toolchain_provenance.log 2>&1
tee -a logs/qualification.log < logs/toolchain_provenance.log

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

step "static red-flag scans (runner delta)"
SCAN_DIR=logs/static_scans
mkdir -p "$SCAN_DIR"
SCAN_FILES=()
for f in src/wide_host.hpp src/wide_host.cpp src/wide_runner.cpp \
    tests/test_wide_host.cpp tests/test_receipt_schema.py \
    tools/audit_isa.py tools/check_no_cooperative.py tools/check_receipt_schema.py \
    tools/check_target_kernels.py tools/memwatch.py tools/privacy_scan.py \
    tools/verify_device_code.py tools/verify_pinned.py \
    build.sh README.md provenance.md PRIOR_OBJECTIONS.md; do
    if [ -f "$f" ]; then SCAN_FILES+=("$f"); fi
done
SKILLS_DIR="${SKILLS_DIR:-$HOME/.local/share/halomesh/checks}"
set +e
python3 -I "$SKILLS_DIR/engine-perf-integrity/scripts/perf_redflag_scan.py" \
    --files "${SCAN_FILES[@]}" > "$SCAN_DIR/perf_redflag_scan.log" 2>&1
perf_rc=$?
python3 -I "$SKILLS_DIR/ml-integrity/scripts/ml_redflag_scan.py" \
    --files "${SCAN_FILES[@]}" > "$SCAN_DIR/ml_redflag_scan.log" 2>&1
ml_rc=$?
python3 -I "$SKILLS_DIR/cleanup/scripts/find_litter.py" \
    "${SCAN_FILES[@]}" > "$SCAN_DIR/find_litter.log" 2>&1
litter_rc=$?
set -e
echo "perf_redflag_scan_rc=$perf_rc ml_redflag_scan_rc=$ml_rc find_litter_rc=$litter_rc scanned_files=${#SCAN_FILES[@]}" \
    > "$SCAN_DIR/scan_rcs.log"
cat "$SCAN_DIR/scan_rcs.log" | tee -a logs/qualification.log
if [ "$perf_rc" -ge 2 ] || [ "$ml_rc" -ge 2 ] || [ "$litter_rc" -ge 2 ]; then
    echo "ERROR: static scanner usage/git error" >&2
    exit 1
fi
echo "compile_warnings=$(grep -c 'warning:' logs/build.log || true)" > "$SCAN_DIR/dead_vars_check.log"
if grep -rnE "\b(TODO|FIXME|XXX)\b" src tests tools build.sh 2>/dev/null | grep -v "privacy_scan.py" >> "$SCAN_DIR/dead_vars_check.log"; then :; fi
cat "$SCAN_DIR/dead_vars_check.log"
if [ ! -f "$SCAN_DIR/disposition.tsv" ]; then
    echo "ERROR: missing logs/static_scans/disposition.tsv" >&2
    exit 1
fi
python3 -I - <<'PY' 2>&1 | tee "$SCAN_DIR/disposition_check.log"
import re
from pathlib import Path
d = Path("logs/static_scans")
hits = []
rx = re.compile(r"^(HIGH|CHECK)\s+(\S+)\s+(\S+):(\d+)\s+\[(added|removed|file)\]$")
for scan, fn in (("perf_redflag_scan", "perf_redflag_scan.log"), ("ml_redflag_scan", "ml_redflag_scan.log")):
    for line in (d / fn).read_text().splitlines():
        m = rx.match(line)
        if m:
            hits.append((scan, m.group(2), m.group(3), m.group(4), m.group(1)))
sec = None
for line in (d / "find_litter.log").read_text().splitlines():
    sm = re.match(r"^== (.+) \((\d+)\)$", line)
    if sm:
        sec = sm.group(1)
        continue
    if sec is None or line.startswith("      "):
        continue
    lm = re.match(r"^  (\S+?)(?::(\d+))?$", line)
    if lm and not lm.group(1).startswith("Also"):
        hits.append(("find_litter", sec, lm.group(1), lm.group(2) or "", "CHECK"))
rows = []
for i, line in enumerate((d / "disposition.tsv").read_text().splitlines(), 1):
    if i == 1 and line.startswith("scan\t"):
        continue
    if not line.strip():
        continue
    parts = line.split("\t")
    if len(parts) != 8:
        raise SystemExit(f"disposition.tsv line {i}: expected 8 tab columns, got {len(parts)}")
    rows.append(parts)
hit_keys = {}
for scan, rule, path, line, sev in hits:
    hit_keys[(scan, rule, path, line)] = sev
row_keys = {}
for scan, hid, sev, rule, path, line, disp, reason in rows:
    k = (scan, rule, path, line)
    if k in row_keys:
        raise SystemExit(f"duplicate disposition row for {k}")
    if disp not in ("Justified", "False positive", "Fixed"):
        raise SystemExit(f"bad disposition {disp!r} for {k}")
    if not reason.strip():
        raise SystemExit(f"empty reason for {k}")
    row_keys[k] = disp
missing = sorted(set(hit_keys) - set(row_keys))
extra = sorted(set(row_keys) - set(hit_keys))
if missing or extra:
    print(f"missing dispositions ({len(missing)}): {missing[:5]}")
    print(f"extra dispositions ({len(extra)}): {extra[:5]}")
    raise SystemExit("DISPOSITION CHECK FAIL")
from collections import Counter
c = Counter(s for s, *_ in hits)
print(f"DISPOSITION CHECK PASS: {len(hits)} hits covered 1:1 "
      f"(perf={c['perf_redflag_scan']} ml={c['ml_redflag_scan']} litter={c['find_litter']})")
PY
tee -a logs/qualification.log < "$SCAN_DIR/disposition_check.log"

step "privacy scan"
SCAN_PATHS=(src tests tools pinned README.md build.sh)
for f in provenance.md PRIOR_OBJECTIONS.md; do
    if [ -f "$f" ]; then SCAN_PATHS+=("$f"); fi
done
python3 -I tools/privacy_scan.py "${SCAN_PATHS[@]}" > logs/privacy_scan.log 2>&1
python3 -I tools/privacy_scan.py logs build >> logs/privacy_scan.log 2>&1
cat logs/privacy_scan.log
tail -2 logs/privacy_scan.log | tee -a logs/qualification.log
if grep -q "PRIVACY SCAN FAIL" logs/privacy_scan.log; then
    echo "ERROR: privacy scan failed" >&2
    exit 1
fi
echo "QUALIFICATION PASS" | tee -a logs/qualification.log
