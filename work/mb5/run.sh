#!/usr/bin/env bash
# B5 reproducible driver. One job, one core, serialized on lock 4.
# Inputs are read-only; nothing outside this folder is written.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
CORE=4
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
cd "$HERE" || exit 1
ulimit -c 0
ulimit -f 16384

run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
BASE="--sessions 8 --input-tokens 409600 --ranks 3 --drafter-kind mtp --spec-drafts 8"

echo "== 1. build =="
run g++ -std=c++20 -O2 -Wall -Wextra -o memrecon memrecon.cpp || exit 1

echo "== 2. selftest (engine static_assert identities) =="
run ./memrecon --selftest || exit 1

echo "== 3. source audit (every compiled constant vs the cited source) =="
run ./memrecon --constants > constants.tsv || exit 1
run python3 source_audit.py constants.tsv > audit.txt 2>&1
echo "audit exit=$?"
tail -1 audit.txt

echo "== 4. primary shape =="
run ./memrecon --table --json primary.json $BASE --gen-tokens 0 \
  --kv-pool-bytes 4294967296 --max-context-tokens 1048576
echo "primary exit=$? (expect 0)"

echo "== 5. primary shape with a cold prefill overlapping decode =="
run ./memrecon --table --json primary_cold.json $BASE --gen-tokens 0 \
  --cold-prefill-extra 1 --cold-prefill-tokens 409600 \
  --kv-pool-bytes 4294967296 --max-context-tokens 1048576 > cold.txt 2>&1
echo "cold exit=$? (expect 0)"
grep -E 'TOTAL|max generation|resident per rank|resident \+ reserve' cold.txt

echo "== 6. illustrative operator inputs (hypothetical, NOT the cluster value) =="
run ./memrecon --table --json illustrative.json $BASE --gen-tokens 0 \
  --node-budget 137438953472 --backbone 64424509440 --drafter 8589934592 > illus.txt 2>&1
echo "illustrative exit=$? (expect 0)"
grep -E 'kv_limit|runtime KV pool|kv_used|user_quota|resident per rank|unaccounted' illus.txt

echo "== 6b. control plane admits more KV than the runtime pool can hold =="
run ./memrecon --json neg_pool.json $BASE --gen-tokens 0 --kv-pool-bytes 2147483648
echo "neg_pool exit=$? (expect 1: the runtime pool is smaller than the admitted shape)"

echo "== 7. negative control: drop a separate allocation (rdma_pools) =="
run ./memrecon --json neg_drop_rdma.json $BASE --inject drop:rdma_pools
echo "neg_drop_rdma exit=$? (expect 1)"

echo "== 8. negative control: drop the required Engram reserve =="
run ./memrecon --json neg_drop_reserve.json $BASE --inject drop:engram_required_reserve
echo "neg_drop_reserve exit=$? (expect 1)"

echo "== 9. negative control: drop the fragmented-page term =="
run ./memrecon --json neg_drop_frag.json $BASE --gen-tokens 1000 \
  --inject drop:kv.fragmented_page
echo "neg_drop_frag exit=$? (expect 1)"

echo "== 9b. negative control: drop one arena region (h_bf16) =="
run ./memrecon --json neg_drop_region.json $BASE --inject drop:arena.h_bf16
echo "neg_drop_region exit=$? (expect 1)"

echo "== 10. negative control: drop the speculative transient pages =="
run ./memrecon --json neg_drop_spec.json $BASE --inject drop:kv.speculative_transient
echo "neg_drop_spec exit=$? (expect 1)"

echo "== 11. negative control: mix full and prefix-shared counts =="
run ./memrecon --json neg_mix.json $BASE --prefix-shared-tokens 409600 \
  --inject mix-prefix-shared
echo "neg_mix exit=$? (expect 1)"

echo "== 12. blocked shapes (each must exit 2 and produce no reconciliation) =="
: > blocked.txt
for args in "--sessions 300" "--input-tokens 409601" "--ranks 2" \
            "--max-context-tokens 262144" "--input-tokens 1048577" \
            "--spec-drafts 600" "--kv-pool-bytes 1000" \
            "--prefix-shared-tokens 409600" "--spec-drafts 100"; do
  echo "--- $args" >> blocked.txt
  run ./memrecon --json /dev/null $args >> blocked.txt 2>&1
  echo "exit=$?" >> blocked.txt
done
cat blocked.txt

echo "== 13. checksums =="
run sha256sum memrecon.cpp source_audit.py run.sh PLAN.md REPORT.md primary.json \
  primary_cold.json illustrative.json neg_drop_rdma.json neg_drop_reserve.json \
  neg_drop_frag.json neg_drop_spec.json neg_mix.json neg_pool.json neg_drop_region.json constants.tsv audit.txt \
  blocked.txt > SHA256SUMS.txt
cat SHA256SUMS.txt
echo "== done =="
