#!/usr/bin/env bash
# md1 reproducible driver: manifest, self-test, and the fixture-only comparisons.
# Usage: run.sh <review-dir> [core]
# One core, one job, no builds, no network, no service, no target.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REVIEW="${1:?usage: run.sh <review-dir> [core]}"
CORE="${2:-15}"
LOCK="$REVIEW/cycle/limits/$CORE"

export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE/artifacts"
ulimit -c 0 -f 16384
mkdir -p "$HERE/artifacts" "$HERE/manifest"

serial() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== 1. verify inputs and freeze the exact-comparison manifest =="
serial python3 "$HERE/src/md1_inputs.py" \
  --review "$REVIEW" --out "$HERE/artifacts" \
  --manifest "$HERE/manifest/comparison_manifest.json" \
  --rules "$HERE/manifest/decision_rules.json"

echo "== 2. controller self-test (negative control, positive control, one fixture per gate) =="
serial python3 "$HERE/src/md1_selftest.py" > "$HERE/artifacts/selftest.log" 2>&1
tail -3 "$HERE/artifacts/selftest.log"

echo "== 3. original vs unchanged-packet Y12 (primary), neutral fixture =="
rm -rf "$HERE/artifacts/run-y12-neutral"
serial python3 "$HERE/src/md1_controller.py" \
  --manifest "$HERE/manifest/comparison_manifest.json" \
  --rules "$HERE/manifest/decision_rules.json" \
  --out "$HERE/artifacts/run-y12-neutral" --arm y12 --run-id y12-neutral

echo "== 4. original vs unchanged-packet C13 (independent alternative), neutral fixture =="
rm -rf "$HERE/artifacts/run-c13-neutral"
serial python3 "$HERE/src/md1_controller.py" \
  --manifest "$HERE/manifest/comparison_manifest.json" \
  --rules "$HERE/manifest/decision_rules.json" \
  --out "$HERE/artifacts/run-c13-neutral" --arm c13 --run-id c13-neutral

echo "== 5. synthetic positive control under the Y12 arm identity =="
rm -rf "$HERE/artifacts/run-y12-synthetic-control"
serial python3 "$HERE/src/md1_controller.py" \
  --manifest "$HERE/manifest/comparison_manifest.json" \
  --rules "$HERE/manifest/decision_rules.json" \
  --out "$HERE/artifacts/run-y12-synthetic-control" --arm y12 \
  --profile '{"base_period_ns": 18000000}' --run-id y12-synthetic-control

echo "== 6. synthetic positive control under the C13 arm identity =="
rm -rf "$HERE/artifacts/run-c13-synthetic-control"
serial python3 "$HERE/src/md1_controller.py" \
  --manifest "$HERE/manifest/comparison_manifest.json" \
  --rules "$HERE/manifest/decision_rules.json" \
  --out "$HERE/artifacts/run-c13-synthetic-control" --arm c13 \
  --profile '{"base_period_ns": 18000000}' --run-id c13-synthetic-control

echo "== 7. checksums =="
cd "$HERE"
find PLAN.md run.sh manifest src artifacts -type f \
  ! -name 'CHECKSUMS.sha256' -print0 \
  | sort -z | xargs -0 sha256sum > artifacts/CHECKSUMS.sha256
wc -l < artifacts/CHECKSUMS.sha256
echo "done"