#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
umask 077
if [ "${1-}" != locked ]; then
    exec flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6 taskset -c 6 bash ./run.sh locked
fi
ulimit -S -c 0 || true
cap_soft() {
    local flag=$1 want=$2 hard
    hard=$(ulimit -H "$flag")
    if [ "$hard" = unlimited ] || [ "$hard" -ge "$want" ]; then
        ulimit -S "$flag" "$want"
    else
        ulimit -S "$flag" "$hard"
    fi
}
cap_soft -f 16384
cap_soft -v 645120
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
PIN=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y16
CC_FLAGS=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
          -fvisibility=hidden -fPIC)
WRAP_FLAGS=(-Wl,--wrap=_Znwm -Wl,--wrap=_Znam -Wl,--wrap=_ZdlPv -Wl,--wrap=_ZdlPvm
            -Wl,--wrap=_ZdaPv -Wl,--wrap=_ZdaPvm -Wl,--wrap=explicit_bzero)
cleanup_files=(funcs.inc scrub.inc diff diff.su controls cleanup bench diff_clang
               controls_clang diff_ubsan diff_asan)
trap 'rm -f "${cleanup_files[@]}"' EXIT

python3 verify.py | tee verify.log
python3 gen.py "$PIN" runtime/src/dspine2.cpp funcs.inc scrub.inc | tee gen.log

: > results_build_rss.txt
echo "--- g++ diff" | tee results_diff_gcc.txt
/usr/bin/time -f 'compile RSS %M KiB' g++ "${CC_FLAGS[@]}" -fstack-usage diff.cpp -o diff \
    2>> results_build_rss.txt
/usr/bin/time -f 'run RSS %M KiB' ./diff 2>> results_build_rss.txt | tee -a results_diff_gcc.txt
grep -E 'funcs\.inc:[0-9]+:[0-9]+:(void|uint32_t) (base_ref|y16|d166)::dspine2_merge_topk' diff.su \
    | cut -c1-240 > results_stack_usage.txt || true

echo "--- g++ controls" | tee results_controls_gcc.txt
/usr/bin/time -f 'compile RSS %M KiB' g++ "${CC_FLAGS[@]}" -DMUTATE diff.cpp -o controls \
    2>> results_build_rss.txt
/usr/bin/time -f 'run RSS %M KiB' ./controls 2>> results_build_rss.txt | tee -a results_controls_gcc.txt

echo "--- g++ cleanup" | tee results_cleanup_gcc.txt
/usr/bin/time -f 'compile RSS %M KiB' g++ "${CC_FLAGS[@]}" cleanup.cpp "${WRAP_FLAGS[@]}" -o cleanup \
    2>> results_build_rss.txt
for m in d166 mut_no_tls mut_no_fast mut_no_fb y16; do
    echo "=== $m" | tee -a results_cleanup_gcc.txt
    /usr/bin/time -f 'RSS %M KiB' ./cleanup "$m" 2>> results_build_rss.txt | tee -a results_cleanup_gcc.txt
done

echo "--- clang diff" | tee results_diff_clang.txt
/usr/bin/time -f 'compile RSS %M KiB' clang++ "${CC_FLAGS[@]}" diff.cpp -o diff_clang \
    2>> results_build_rss.txt
/usr/bin/time -f 'run RSS %M KiB' ./diff_clang 2>> results_build_rss.txt | tee -a results_diff_clang.txt

echo "--- clang controls" | tee results_controls_clang.txt
/usr/bin/time -f 'compile RSS %M KiB' clang++ "${CC_FLAGS[@]}" -DMUTATE diff.cpp -o controls_clang \
    2>> results_build_rss.txt
/usr/bin/time -f 'run RSS %M KiB' ./controls_clang 2>> results_build_rss.txt | tee -a results_controls_clang.txt

echo "--- clang ubsan bounds diff" | tee results_diff_ubsan.txt
/usr/bin/time -f 'compile RSS %M KiB' clang++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off -fsanitize=undefined,bounds -fno-sanitize-recover=all \
    -D_GLIBCXX_ASSERTIONS diff.cpp -o diff_ubsan 2>> results_build_rss.txt
/usr/bin/time -f 'run RSS %M KiB' ./diff_ubsan 2>> results_build_rss.txt | tee -a results_diff_ubsan.txt

echo "--- clang asan ubsan bounds diff" | tee results_diff_asan.txt
/usr/bin/time -f 'compile RSS %M KiB' clang++ -std=c++20 -O1 -DNDEBUG -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off -fsanitize=address,undefined,bounds -fno-sanitize-recover=all \
    -D_GLIBCXX_ASSERTIONS diff.cpp -o diff_asan 2>> results_build_rss.txt
hard_v=$(ulimit -H -v)
if [ "$hard_v" = unlimited ] || [ "$hard_v" -ge 16777216 ]; then
    (
        ulimit -S -v unlimited
        export ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=64
        /usr/bin/time -f 'run RSS %M KiB' ./diff_asan 2>> results_build_rss.txt
    ) | tee -a results_diff_asan.txt
else
    echo "ASan run skipped in this shell: hard address-space limit $hard_v prevents shadow mapping" \
        | tee -a results_diff_asan.txt
fi

echo "--- g++ bench" | tee results_bench_gcc.txt
/usr/bin/time -f 'compile RSS %M KiB' g++ "${CC_FLAGS[@]}" bench.cpp -o bench 2>> results_build_rss.txt
/usr/bin/time -f 'run RSS %M KiB' ./bench 2>> results_build_rss.txt | tee -a results_bench_gcc.txt

python3 verify.py | tee verify_final.log
echo "ALL PASS"
