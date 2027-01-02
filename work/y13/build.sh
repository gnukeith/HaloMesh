#!/usr/bin/env bash
# y13 build: pinned extraction + candidate + mutants, one job, no HIP, no -march.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
cd "$W"

python3 - <<'PY'
import re, pathlib
w = pathlib.Path('.')
src = (w/'candidate_unordered_fast.inc').read_text()

# Mutant A: threshold off by one (selects the (need_bnd+1)-th smallest key).
a = src.replace('K + (need_bnd - 1u)', 'K + need_bnd').replace('K[need_bnd - 1u]', 'K[need_bnd]')
assert a != src and 'K + need_bnd' in a and 'K[need_bnd]' in a, 'mutant A substitution failed'
assert 'need_bnd - 1u' not in a, 'mutant A left an original threshold behind'
(w/'mutant_threshold.inc').write_text(a)

# Mutant B: emits the "==" group interleaved with the "<" group instead of appending it.
old = """            size_t w = acc;
            for (uint32_t i = 0; i < m; ++i)
                if ((BND[i] & ~1ULL) < thresh) KEEP[w++] = BND[i];
            for (uint32_t i = 0; i < m && w < keep; ++i)
                if ((BND[i] & ~1ULL) == thresh) KEEP[w++] = BND[i];
"""
new = """            size_t w = acc;
            for (uint32_t i = 0; i < m && w < keep; ++i)
                if ((BND[i] & ~1ULL) <= thresh) KEEP[w++] = BND[i];
"""
assert old in src, 'mutant B anchor not found'
(w/'mutant_interleave.inc').write_text(src.replace(old, new))
print('mutants written')
PY

CXXFLAGS="-std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror"
g++ $CXXFLAGS -o harness harness.cpp
echo "built: $(sha256sum harness | cut -c1-16)"
