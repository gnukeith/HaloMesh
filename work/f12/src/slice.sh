#!/bin/bash
# Extract the REAL production text of TokenSink (declaration) and
# TokenSink::emit (definition) from the supplied sources. Nothing is retyped:
# the harness compiles these slices verbatim.
# usage: slice.sh <variant> <runtime_internal.hpp> <forward.cpp> <outdir>
set -euo pipefail
variant="$1"; ri="$2"; fw="$3"; out="$4"
mkdir -p "$out"
awk '/^struct TokenSink \{/,/^\};/' "$ri" > "$out/${variant}_sink_decl.inc"
awk '/^void TokenSink::emit\(/,/^\}/' "$fw" > "$out/${variant}_sink_emit.inc"
grep -q 'void emit' "$out/${variant}_sink_decl.inc"
grep -q 's.finished = true' "$out/${variant}_sink_emit.inc"
sha256sum "$out/${variant}_sink_decl.inc" "$out/${variant}_sink_emit.inc" > "$out/${variant}_slices.sha256"
wc -l "$out/${variant}_sink_decl.inc" "$out/${variant}_sink_emit.inc"
