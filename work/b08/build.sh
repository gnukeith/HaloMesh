#!/usr/bin/env bash
# B08 build: compiles the UNMODIFIED reference sources for the host CPU and links the trace.
# No HIP toolchain, no Cargo, no network. One job, pinned to core 9 by run.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
REF="${B08_REF:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels}"
SRC="$ROOT/src"
OUT="$ROOT/build"
mkdir -p "$OUT"

if [[ "${B08_SKIP_PINS:-0}" != "1" ]]; then
    echo "== pinned source hashes"
    (cd "$REF" && sha256sum -c "$ROOT/pins.sha256")
fi

CXX="${CXX:-g++}"
OPT="${B08_OPT:--O2}"
FLAGS="-std=c++20 $OPT -g0 -ffunction-sections -fdata-sections -fno-fast-math -ffp-contract=off"
FLAGS="$FLAGS -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=0 -Wall -Wextra -Wno-unused-parameter"
INC="-I$ROOT/stub -I$REF/runtime/src -I$REF/runtime/include -I$REF/include -I$REF/transport/include -I$REF/hip -I$SRC"

TU_SRC="$REF/runtime/src/spec.cpp $REF/runtime/src/engine.cpp $REF/runtime/src/dspine2.cpp"
TU_SRC="$TU_SRC $REF/runtime/src/collectives.cpp $REF/runtime/src/math.cpp $REF/runtime/src/prefix.cpp"
for f in $TU_SRC; do
    b="$(basename "$f" .cpp)"
    echo "== compiling $b.cpp"
    $CXX $FLAGS $INC -c "$f" -o "$OUT/$b.o"
done
echo "== compiling host shim"
$CXX $FLAGS $INC -c "$ROOT/stub/stub_defs.cpp" -o "$OUT/stub_defs.o"
echo "== compiling trace"
$CXX $FLAGS $INC ${B08_DEFS:-} -c "$SRC/trace.cpp" -o "$OUT/trace.o"

echo "== linking (undefined project symbols become loud traps)"
OBJS="$OUT/spec.o $OUT/engine.o $OUT/dspine2.o $OUT/collectives.o $OUT/math.o $OUT/prefix.o $OUT/stub_defs.o $OUT/trace.o"
LIBS="-lpthread -ldl -lm"
printf ".text\n" > "$OUT/traps.S"
$CXX -c "$OUT/traps.S" -o "$OUT/traps.o"
for attempt in 1 2 3 4 5 6 7 8; do
    if $CXX -o "$OUT/b08_trace" $OBJS "$OUT/traps.o" -Wl,--gc-sections -Wl,--no-demangle $LIBS 2> "$OUT/link.err"; then
        echo "== linked after $attempt attempt(s)"
        break
    fi
    mapfile -t syms < <(grep -o "undefined reference to .[^']*'" "$OUT/link.err" | sed "s/undefined reference to .//; s/'$//" | sort -u)
    if [[ ${#syms[@]} -eq 0 ]]; then
        echo "== link failed without new undefined symbols"; sed -n '1,40p' "$OUT/link.err"; exit 1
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
test -x "$OUT/b08_trace"
echo "== built $OUT/b08_trace"