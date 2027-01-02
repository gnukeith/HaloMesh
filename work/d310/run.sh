#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
CYCLE="${HM_D310_CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
Q="$CYCLE/compare-v1"
OUT_DIR="${HM_D310_OUT:-$HERE/out}"
mkdir -p "$OUT_DIR/d306_control"
export TMPDIR="$OUT_DIR"
export HM_D310_CYCLE="$CYCLE"
export HM_D310_OUT="$OUT_DIR"

for p in d306 d267 d280 d286 md9; do
  (cd "$Q/$p" && sha256sum -c --quiet manifest.sha256)
done
(cd "$CYCLE" && sha256sum -c --quiet "$HERE/inputs.sha256")

exec flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 \
  taskset -c 2 bash -c '
    set -euo pipefail
    HERE="$1"; Q="$2"; CYCLE="$3"; OUT_DIR="$4"
    start_ns=$(date +%s%N)
    HM_D306_CYCLE="$CYCLE" HM_D306_OUT="$OUT_DIR/d306_control" \
      python3 -B "$Q/d306/lifecycle_model.py"
    HM_D310_CYCLE="$CYCLE" HM_D310_OUT="$OUT_DIR" \
      python3 -B "$HERE/d310_witness.py"
    end_ns=$(date +%s%N)
    printf "wall_ns=%d\nwall_s=%.6f\nscope=d306_control+d310_witness_under_lock_2_taskset_2\n" \
      "$((end_ns - start_ns))" "$(awk -v a="$start_ns" -v b="$end_ns" "BEGIN{printf \"%.6f\", (b-a)/1000000000}")" \
      > "$OUT_DIR/run_time.txt"
  ' _ "$HERE" "$Q" "$CYCLE" "$OUT_DIR"
