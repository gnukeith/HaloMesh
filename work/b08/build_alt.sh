#!/usr/bin/env bash
# B08 alternate build: same sources, but from the patched private scratch copy, plus the
# policy object. The default arm of this binary must reproduce the reference binary exactly.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
S="$ROOT/scratch"
OUT="$ROOT/build_alt"
mkdir -p "$OUT"
test -d "$S/runtime/src" || bash "$ROOT/make_scratch.sh"
CXX="${CXX:-g++}"
OPT="${B08_OPT:--O2}"
FLAGS="-std=c++20 $OPT -g0 -ffunction-sections -fdata-sections -fno-fast-math -ffp-contract=off"
FLAGS="$FLAGS -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=0 -Wall -Wextra -Wno-unused-parameter"
INC="-I$ROOT/stub -I$S/runtime/src -I$S/runtime/include -I$S/include -I$S/transport/include -I$S/hip -I$ROOT/src"
for b in spec engine dspine2 collectives math prefix; do
    echo "== compiling scratch $b.cpp"
    $CXX $FLAGS $INC -include "$ROOT/src/b08_hook.hpp" -c "$S/runtime/src/$b.cpp" -o "$OUT/$b.o"
done
echo "== compiling host shim, policy and trace"
$CXX $FLAGS $INC -c "$ROOT/stub/stub_defs.cpp" -o "$OUT/stub_defs.o"
$CXX $FLAGS $INC -c "$ROOT/src/b08_policy.cpp" -o "$OUT/b08_policy.o"
$CXX $FLAGS $INC -DB08_PATCHED -c "$ROOT/src/trace.cpp" -o "$OUT/trace.o"
OBJS="$OUT/spec.o $OUT/engine.o $OUT/dspine2.o $OUT/collectives.o $OUT/math.o $OUT/prefix.o $OUT/stub_defs.o $OUT/b08_policy.o $OUT/trace.o"
LIBS="-lpthread -ldl -lm"
printf ".text\n" > "$OUT/traps.S"
$CXX -c "$OUT/traps.S" -o "$OUT/traps.o"
for attempt in 1 2 3 4 5 6 7 8; do
    if $CXX -o "$OUT/b08_trace_alt" $OBJS "$OUT/traps.o" -Wl,--gc-sections -Wl,--no-demangle $LIBS 2> "$OUT/link.err"; then
        echo "== linked after $attempt attempt(s)"
        break
    fi
    mapfile -t syms < <(grep -o "undefined reference to .[^']*'" "$OUT/link.err" | sed "s/undefined reference to .//; s/'$//" | sort -u)
    if [[ ${#syms[@]} -eq 0 ]]; then
        echo "== link failed without new undefined symbols"; sed -n "1,40p" "$OUT/link.err"; exit 1
    fi
    echo "== trapping ${#syms[@]} undefined symbol(s)"
    {
        echo ".text"
        for s in "${syms[@]}"; do
            echo ".globl $s"
            echo ".type $s, @function"
            echo "$s:"
            echo "    lea .Lb08name_$s(%rip), %rdi"
            echo "    call b08_trap"
            echo "    ud2"
        done
        echo ".section .rodata"
        for s in "${syms[@]}"; do
            echo ".Lb08name_$s: .asciz \"$s\""
        done
        echo ".text"
    } >> "$OUT/traps.S"
    $CXX -c "$OUT/traps.S" -o "$OUT/traps.o"
done
test -x "$OUT/b08_trace_alt"
echo "== built $OUT/b08_trace_alt"