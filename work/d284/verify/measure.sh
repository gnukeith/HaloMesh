set -euo pipefail
r="$Y/candidate"
awk '/^\/\/ Return the first row that needs generic filtering/{p=1} /^hm_engine_status_t dspine2_init_caches/{p=0} p' "$r/runtime/src/dspine2.cpp" >merge.inc
sed -n '624,814p' "$Y/base/runtime/src/dspine2.cpp" > base.inc
sed -n '25,34p' "$r/runtime/tests/test_runtime.cpp" > check.inc
/usr/bin/time -f 'compile RSS=%M KiB' "$1" -DPAIRS="$2" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$r/runtime/src" -I"$r/runtime/include" -I"$r/include" -I"$r/transport/include" measure.cpp -o measure
/usr/bin/time -f 'measure RSS=%M KiB' ./measure >"$1-$2.dat"
python3 gate.py "$1-$2.dat"
