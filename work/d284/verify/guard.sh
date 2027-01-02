set -euo pipefail
r="$Y/candidate"
awk '/^\/\/ Return the first row that needs generic filtering/{p=1} /^hm_engine_status_t dspine2_init_caches/{p=0} p' "$r/runtime/src/dspine2.cpp" >merge.inc
sed -n '624,814p' "$Y/base/runtime/src/dspine2.cpp" > base.inc
sed -n '25,34p' "$r/runtime/tests/test_runtime.cpp" > check.inc
/usr/bin/time -f 'compile RSS=%M KiB' clang++ -std=c++20 -O1 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -I"$r/runtime/src" -I"$r/runtime/include" -I"$r/include" -I"$r/transport/include" guard.cpp -o guard
/usr/bin/time -f 'test RSS=%M KiB' ./guard
