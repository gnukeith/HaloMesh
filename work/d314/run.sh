#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
ulimit -f 16384 || true
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
N=7
MODE=${1:-all}
if [[ ${D314_LOCKED:-no} != yes ]]; then
    exec flock -x "$C/limits/$N" taskset -c $N env D314_LOCKED=yes bash "$HERE/run.sh" "$@"
fi
shift || true
[[ $(taskset -pc $$) == *": $N" ]]
# pins
(cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
for d in p10 d292 d268 p9 d293 d303; do (cd "$C/compare-v1/$d" && sha256sum --quiet -c manifest.sha256); done
(cd "$C/compare-v1/d268" && sha256sum --quiet -c supplement.sha256 && sha256sum --quiet -c ../p9/base.sha256)
(cd "$C/compare-v1/d292" && sha256sum --quiet -c frozen.sha256)
b_old=$(mktemp -d "$HERE/build-old.XXXXXX")
b_new=$(mktemp -d "$HERE/build-new.XXXXXX")
trap 'rm -rf -- "$b_old" "$b_new"' EXIT
CYCLE="$C" python3 -B "$C/compare-v1/d268/extract.py" "$b_old" >/dev/null
CYCLE="$C" python3 -B "$C/compare-v1/d268/extract.py" "$b_new" >/dev/null
# old binding anchors
cp "$C/compare-v1/d268/caller.hpp" "$b_old/caller.hpp"
grep -qF 'Rng vrng(mix64(sp.seed ^ (plan.step_id' "$b_old/verify_one_row.inc"
[[ $(grep -cF 'Rng vrng(mix64(sp.seed ^ (plan.step_id' "$b_old/verify_one_row.inc") == 1 ]]
[[ $(grep -cF 'seed = mix64(sp.seed ^ (plan.step_id' "$C/compare-v1/d268/caller.hpp") == 1 ]]
grep -qF 'x += 0x9e3779b97f4a7c15ULL;' "$b_old/forward.inc"
grep -qF 'fwd_mix64(fwd_mix64(seed ^ step)' "$b_old/forward.inc"
# corrected p10 helper/observer binding on a copy
cp "$C/compare-v1/d268/caller.hpp" "$b_new/caller.hpp"
cp "$C/compare-v1/p10/caller_d293.hpp" "$b_new/caller_d293.hpp"
cp "$C/compare-v1/p10/driver.cpp" "$b_new/driver.cpp"
cp "$C/compare-v1/p10/d293.cpp" "$b_new/d293.cpp"
(cd "$b_new" && CYCLE="$C" python3 -B "$C/compare-v1/p10/bind.py" "$b_new" >/dev/null)
[[ $(grep -cF 'Rng vrng(fwd_mix64(sp.seed ^ (plan.step_id' "$b_new/verify_one_row.inc") == 1 ]]
! grep -qF 'Rng vrng(mix64(' "$b_new/verify_one_row.inc"
[[ $(grep -cF 'seed = fwd_mix64(sp.seed ^ (plan.step_id' "$b_new/caller.hpp") == 1 ]]
! grep -qF 'seed = mix64(sp.seed ^ (plan.step_id' "$b_new/caller.hpp"
grep -qF 'x += 0x9e3779b97f4a7c15ULL;' "$b_new/forward.inc"
grep -qF 'fwd_mix64(fwd_mix64(seed ^ step)' "$b_new/forward.inc"
python3 -B - <<'PY' "$b_new"
import sys
from pathlib import Path
f=Path('/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y21/candidate/runtime/src/forward.cpp').read_text().splitlines(True)
b=Path(sys.argv[1])
h=(b/'verify_one_row.inc').read_text().split('\n',1)[1]
assert h.replace('fwd_mix64(','mix64(')==''.join(f[3132:3201]),'verify anchor'
fw=(b/'forward.inc').read_text().split('\n',1)[1]
assert fw.replace('fwd_mix64(','mix64(')==''.join(f[495:506]),'forward anchor'
assert 'x += 0x9e3779b97f4a7c15ULL;' in fw
print('ANCHORS verify_one_row.inc==forward.cpp:3133-3201 forward.inc==forward.cpp:496-506 OK')
PY
Y="$C/pinned/y21/candidate"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -pthread -I"$C/compare-v1/d270"
       -I"$Y/runtime/src" -I"$Y/runtime/include" -I"$Y/include" -I"$Y/hip"
       -I"$Y/transport/include")
build() { # variant cc out
    local var=$1 cc=$2 out=$3 bd=$b_old fw=0
    if [[ $var == new ]]; then bd=$b_new; fw=1; fi
    "$cc" --version | sed -n '1p'
    "$cc" -I"$bd" "${flags[@]}" -DD314_FWD=$fw "$HERE/d314.cpp" -o "$out"
}
if [[ $MODE == build ]]; then
    build old g++ "$HERE/bin-old-g++"; build new g++ "$HERE/bin-new-g++"; echo BUILD_OK; exit 0
fi
# build binaries once (small temp build dir for bins? keep in HERE then cleanup)
bin_old_g="$b_old/d314-old-g++"; bin_old_c="$b_old/d314-old-clang++"
bin_new_g="$b_new/d314-new-g++"; bin_new_c="$b_new/d314-new-clang++"
build old g++ "$bin_old_g"
build new g++ "$bin_new_g"
if [[ ${1:-$MODE} != masksgonly ]]; then
    build old clang++ "$bin_old_c"
    build new clang++ "$bin_new_c"
fi
run_eval() { # bin out
    (ulimit -v 460800; timeout 300s stdbuf -oL "$1" --eval "$C/compare-v1/d292/frozen.txt" > "$2")
}
run_masks() { # bin out
    (ulimit -v 460800; timeout 420s stdbuf -oL "$1" --masks "$C/compare-v1/d292/frozen.txt" > "$2")
}
if [[ $MODE == all || $MODE == eval ]]; then
    run_eval "$bin_old_g" "$b_old/old-g++.out"
    run_eval "$bin_old_c" "$b_old/old-clang++.out"
    run_eval "$bin_new_g" "$b_new/new-g++.out"
    run_eval "$bin_new_c" "$b_new/new-clang++.out"
    grep -E '^digest=' "$b_old/old-g++.out" | grep -q 'digest=e5e4d6aa8dea5df8 checks=60851 failures=0' || { echo "legacy g++ digest mismatch"; tail -3 "$b_old/old-g++.out"; exit 1; }
    grep -E '^digest=' "$b_old/old-clang++.out" | grep -q 'digest=e5e4d6aa8dea5df8 checks=60851 failures=0' || { echo "legacy clang digest mismatch"; tail -3 "$b_old/old-clang++.out"; exit 1; }
    grep -E '^digest=' "$b_new/new-g++.out" | grep -q 'checks=60851 failures=0' || { echo "corrected g++ fail"; tail -3 "$b_new/new-g++.out"; exit 1; }
    grep -E '^digest=' "$b_new/new-clang++.out" | grep -q 'checks=60851 failures=0' || { echo "corrected clang fail"; tail -3 "$b_new/new-clang++.out"; exit 1; }
    grep -qE '^OBS_CHECK checks=[0-9]+ failures=0$' "$b_old/old-g++.out"
    grep -qE '^OBS_CHECK checks=[0-9]+ failures=0$' "$b_old/old-clang++.out"
    grep -qE '^OBS_CHECK checks=[0-9]+ failures=0$' "$b_new/new-g++.out"
    grep -qE '^OBS_CHECK checks=[0-9]+ failures=0$' "$b_new/new-clang++.out"
    norm_eval() {
        sed -E -e 's/[0-9]+\.[0-9]+/F/g' -e 's/=[ ]+/=/g' -e 's/ +/ /g' -e '/^OBS_CHECK /d' -e '/^d314 D314_FWD=/d' "$1"
    }
    diff -u <(norm_eval "$b_old/old-g++.out") <(norm_eval "$b_old/old-clang++.out")
    diff -u <(norm_eval "$b_new/new-g++.out") <(norm_eval "$b_new/new-clang++.out")
    # old vs new: work/digest/obs lines differ only in seed-vs-serial counts and first_*
    diff -u <(norm_eval "$b_old/old-g++.out") <(norm_eval "$b_new/new-g++.out") > "$HERE/old_vs_new.diff" || true
    cp "$b_old/old-g++.out" "$HERE/legacy_eval.txt"
    cp "$b_new/new-g++.out" "$HERE/corrected_eval.txt"
fi
if [[ $MODE == all || $MODE == masks ]]; then
    run_masks "$bin_new_g" "$b_new/masks-g++.out"
    run_masks "$bin_new_c" "$b_new/masks-clang++.out"
    norm_masks() { sed -E -e 's/[0-9]+\.[0-9]+/F/g' -e 's/=[ ]+/=/g' -e 's/ +/ /g' -e '/^OBS_CHECK /d' "$1"; }
    diff -u <(norm_masks "$b_new/masks-g++.out") <(norm_masks "$b_new/masks-clang++.out")
    cp "$b_new/masks-g++.out" "$HERE/masks.txt"
    grep -qE '^OBS_CHECK checks=[0-9]+ failures=0 ' "$HERE/masks.txt"
fi
if [[ $MODE == all || $MODE == summarize ]]; then
    python3 -B "$HERE/summarize.py" "$HERE/legacy_eval.txt" "$HERE/corrected_eval.txt" "$HERE/masks.txt" > "$HERE/summary.txt"
fi
(cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
for d in p10 d292 d268 p9 d293 d303; do (cd "$C/compare-v1/$d" && sha256sum --quiet -c manifest.sha256); done
echo "D314_RUN_OK mode=$MODE"
