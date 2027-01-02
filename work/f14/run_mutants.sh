#!/usr/bin/env bash
# Run the F14 test against every mutant. Expected: every mutant fails.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
rc=0
for dir in out/mutants/*/; do
  name=$(basename "$dir")
  if ./run_tests.sh "$dir" "$name"; then
    echo "MUTANT_SURVIVED $name"
    rc=1
  else
    echo "MUTANT_KILLED   $name  $(grep -c '^FAIL' "out/tests/$name/stdout") failing checks"
  fi
done
echo "mutants_rc=$rc"
exit "$rc"