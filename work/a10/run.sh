#!/usr/bin/env bash
# A10 causal proposal race: one command, one core, no network, no devices.
# Read-only over ../upstream; writes only inside this directory.
set -euo pipefail
cd "$(dirname "$0")"

echo "== falsification suite =="
taskset -c 8 python3 tests.py

echo
echo "== study (add --quick for a 20 s smoke run) =="
taskset -c 8 python3 study.py "$@"

echo
echo "== artefact checksums =="
sha256sum PLAN.md fixture.py race.py engine.py study.py tests.py run.sh \
          manifest.json results.json
