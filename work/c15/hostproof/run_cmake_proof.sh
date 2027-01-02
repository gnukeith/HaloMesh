#!/usr/bin/env bash
# Configure-only proof for the CTest registration change.
#
# Configures the real CMakeLists.txt of the pinned C14 candidate and of the
# patched C15 candidate with a stub hipcc, then lists the registered tests.
# Nothing is compiled and no device is touched.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STUB="$ROOT/hostproof/stub/bin"
mkdir -p "$STUB"
printf '#!/bin/sh\nexit 0\n' > "$STUB/hipcc"
chmod +x "$STUB/hipcc"

configure() { # <tree> <build> [extra cmake args...]
    local tree="$1" build="$2"; shift 2
    mkdir -p "$(dirname "$build")"
    rm -rf "$build"
    PATH="$STUB:$PATH" cmake -S "$tree" -B "$build" -DTARGET_GPU_ARCH=gfx1151 "$@" \
        > "$build.log" 2>&1 || { echo "CONFIGURE FAILED"; tail -20 "$build.log"; return 1; }
}

list() { # <build>
    ctest --test-dir "$1" -N 2>/dev/null | sed -n 's/^ *Test *#[0-9]*: //p' | sort | tr '\n' ' '
    echo
}

echo "== C14 pinned candidate, default configuration =="
configure scratch/c14 hostproof/cmake/c14-default
echo "registered: $(list hostproof/cmake/c14-default)"
echo "index_shared registered: $(list hostproof/cmake/c14-default | tr ' ' '\n' | grep -c '^index_shared$')"
echo

echo "== C15 patched, default configuration (documented host math suite) =="
configure scratch/c15 hostproof/cmake/c15-default
echo "registered: $(list hostproof/cmake/c15-default)"
echo "index_shared registered: $(list hostproof/cmake/c15-default | tr ' ' '\n' | grep -c '^index_shared$')"
echo

echo "== C15 patched, accelerator configuration =="
configure scratch/c15 hostproof/cmake/c15-accel -DHALOMESH_ACCELERATOR_TESTS=ON
echo "registered: $(list hostproof/cmake/c15-accel)"
echo "index_shared registered: $(list hostproof/cmake/c15-accel | tr ' ' '\n' | grep -c '^index_shared$')"
echo "labels: $(ctest --test-dir hostproof/cmake/c15-accel -N --print-labels 2>/dev/null | tr '\n' ' ')"
echo

echo "== negative control: the fail-closed configure guard =="
GUARD="$ROOT/hostproof/guard"
rm -rf "$GUARD"; mkdir -p "$GUARD"
cat > "$GUARD/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.22)
project(guard LANGUAGES NONE)
enable_testing()
option(HALOMESH_ACCELERATOR_TESTS "Register the mandatory device tests in CTest" OFF)
if(HALOMESH_ACCELERATOR_TESTS)
    if(NOT TEST index_shared)
        message(FATAL_ERROR "accelerator configuration without the mandatory device test")
    endif()
    set_tests_properties(index_shared PROPERTIES LABELS accelerator)
endif()
EOF
if cmake -S "$GUARD" -B "$GUARD/build" -DHALOMESH_ACCELERATOR_TESTS=ON >"$GUARD/log" 2>&1; then
    echo "GUARD DID NOT FIRE (unexpected)"
else
    echo "configure failed as required: $(grep -m1 'accelerator configuration' "$GUARD/log")"
fi
