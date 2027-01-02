#!/bin/sh
# Reproduce neuron D8 host checks. Usage:
#   INPUT_DIR=/path/to/assigned/neurons taskset -c 7 sh work/d149/run.sh
set -eu
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${INPUT_DIR:?set INPUT_DIR to the assigned neurons input directory}"
OUT="$HERE/results"
mkdir -p "$OUT"
PYTHON="${PYTHON:-python3}"
{
  echo "== verify =="
  "$PYTHON" "$HERE/w2_break_even.py" verify --inputs "$INPUT_DIR"
  echo "== selftest =="
  "$PYTHON" "$HERE/w2_break_even.py" selftest --inputs "$INPUT_DIR"
  echo "== analyze =="
  "$PYTHON" "$HERE/w2_break_even.py" analyze --inputs "$INPUT_DIR" --out "$OUT"
} > "$OUT/run.log" 2>&1
echo "D149_RUN_OK"
