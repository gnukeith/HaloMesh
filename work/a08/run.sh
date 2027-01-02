#!/bin/bash
# A08: bounded positive top-k compact exchange, host differential.
# One job on CPU core 3. No HIP, no device, no network, no repo edits.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
export TMPDIR="$PWD"
K=${A08_KERNELS:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels}
src=$K/runtime/src

(cd "$K" && sha256sum --check --quiet -) <<'HASH'
ce7a3619a374b1409b6b5b7fb9348360ed0d0d0e574ec2ef470564c4e2544711  runtime/src/math.cpp
3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c  runtime/src/spec.cpp
49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718  runtime/src/forward.cpp
aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c  runtime/src/runtime_internal.hpp
96723a45cfcb4ef14e07ba4394390eec5deaadc9af0208963d440cfd4d008096  runtime/include/halomesh_runtime.h
fb7367e38bf2113d1de663479e6531ca41064a07f4974b242c4e8aecdc348acd  include/halomesh_kernels.h
f61cebe3238d0278088a02f2f2a447d4f9800680626f0d67111c9f9693704c7f  include/halomesh_engine.h
0acd887dbe9355de75745cbb933aab2ddabecb997f3c592e05082b5568f32ce2  transport/include/halomesh_transport.h
1983e1949ab954ab3b6c1dbe21a27dd2ea5927ff7058e60db0533703682f60a5  transport/include/halomesh_hmidx.h
ede51d2d43d18224b0c7027f65b4f40cd1c6a4bfb20328801b37efaaee25485d  runtime/src/pipeline.hpp
8a42feb63eaa66d0b6c46ccfc1c5744b18a8a2577532edd0b57f1f9b43a33d9f  runtime/src/multirun_ffn_graph.hpp
87a7ef8e6b0a2f7d018640f0a7defa7b67eedbd72b5683e9d1ea271267d010b2  hip/packed.hpp
HASH

work=$(mktemp -d "$PWD/build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

# Native mixers, extracted unmodified.
{
  echo 'namespace hmrt {'
  sed -n '496,506p' "$src/forward.cpp"
  echo '}'
  echo 'namespace propose {'
  sed -n '12,19p' "$src/spec.cpp"
  echo '}'
} > "$work/mixers.inc"

# Native verification lambda, commit loop and draft draw, extracted unmodified.
sed -n '3133,3201p' "$src/forward.cpp" > "$work/verify.inc"
sed -n '3216,3235p' "$src/forward.cpp" > "$work/commit.inc"
sed -n '645,650p' "$src/spec.cpp" > "$work/draft.inc"

# Candidate variants: identical text except the single call that builds a row
# distribution, which is redirected to the compact exchange.
awk 'NR>=3133 && NR<=3201 { if (NR==3137) print "                        a08_build(p_raw, kVocab, sp, p_probs);"; else if (NR!=3138) print }' "$src/forward.cpp" > "$work/verify_compact.inc"
awk 'NR>=645 && NR<=650 { if (NR==645) print "    a08_build(raw + size_t(i - base) * kVocab, kVocab, dp, prob);"; else if (NR!=646) print }' "$src/spec.cpp" > "$work/draft_compact.inc"

# The candidate must differ from the native text in exactly that one call.
for pair in verify draft; do
  n=$(diff "$work/$pair.inc" "$work/$pair"_compact.inc | grep -c '^[<>]' || true)
  [ "$n" -eq 3 ] || { echo "unexpected $pair delta: $n changed lines"; exit 1; }
done

g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread \
    -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -I"$work" -I"$src" -I"$K/runtime/include" -I"$K/include" -I"$K/transport/include" \
    a08_test.cpp -o "$work/a08"

taskset -c 3 "$work/a08"