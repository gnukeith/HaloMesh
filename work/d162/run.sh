#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
ulimit -v 640000
cd -- "$(dirname -- "$0")"
export TMPDIR="$PWD/out" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
export review=/tmp/hm-delivery-study.CoKUaGGX/review
export cycle="$review/cycle"
export v="$review/reference-v8/kernels"
export manifest="$PWD/inputs.sha256"
export patchfile="$PWD/candidate.patch"
flock -x "$cycle/limits/1" taskset -c 1 bash -euo pipefail <<'BUILD'
check_inputs() { (cd "$review" && sha256sum --quiet -c "$manifest"); }
check_inputs
tmp=$(mktemp -d "$TMPDIR/build.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/patch/v/runtime/src" "$tmp/patch/v03/runtime/src" "$tmp/patch/d106/runtime/src"
for arm in v v03 d106; do
    if [[ $arm == v ]]; then root="$v"; else root="$cycle/pinned/$arm/candidate"; fi
    cp "$root/runtime/src/spec.cpp" "$root/runtime/src/forward.cpp" "$tmp/patch/$arm/runtime/src/"
    (cd "$tmp/patch/$arm" && patch -p1 --dry-run --fuzz=0 < "$patchfile" >/dev/null)
done
mkdir -p "$tmp/patch/applied/runtime/src"
cp "$v/runtime/src/spec.cpp" "$v/runtime/src/forward.cpp" "$tmp/patch/applied/runtime/src/"
(cd "$tmp/patch/applied" && patch -p1 < "$patchfile" >/dev/null)
grep -Fq 'double(float(out_logits[k] * inv_t[k]))' "$tmp/patch/applied/runtime/src/spec.cpp"
grep -Fq 'double(float(ps.draft_logit * qr.inv_t_p))' "$tmp/patch/applied/runtime/src/forward.cpp"
src="$v/runtime/src"
{
    sed -n '19,22p' "$src/math.cpp"
    sed -n '191,204p' "$src/math.cpp"
    sed -n '206,336p' "$src/math.cpp"
    sed -n '428,672p' "$src/math.cpp"
    sed -n '674,687p' "$src/math.cpp"
    sed -n '496,506p' "$src/forward.cpp"
    sed -n '928,978p' "$src/collectives.cpp"
    sed -n '24,24p' "$src/spec.cpp"
    sed -n '188,200p' "$src/spec.cpp"
} > "$tmp/host.inc"
for cxx in g++ clang++; do
    command -v "$cxx" >/dev/null || continue
    "$cxx" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
        -ffp-contract=off -I"$tmp" -I"$src" -I"$v/runtime/include" -I"$v/include" \
        -I"$v/transport/include" d162.cpp -o "$tmp/d162.$cxx"
done
if [[ -x "$tmp/d162.g++" ]]; then bin="$tmp/d162.g++"; else bin="$tmp/d162.clang++"; fi
"$bin" all > "$tmp/observed.txt"
for mode in mutate_accept mutate_residual mutate_fix; do
    if "$bin" "$mode" > "$tmp/$mode.txt" 2>&1; then
        echo "negative control $mode survived" >&2
        exit 1
    fi
    printf '%s expected negative control: ' "$mode" >&2
    grep -m1 '^FAIL' "$tmp/$mode.txt" >&2
done
if [[ -x "$tmp/d162.g++" && -x "$tmp/d162.clang++" ]]; then
    "$tmp/d162.clang++" all > "$tmp/observed.clang.txt"
    cmp "$tmp/observed.txt" "$tmp/observed.clang.txt"
fi
check_inputs
cat "$tmp/observed.txt"
BUILD
