#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
python3 - <<'PY2'
from pathlib import Path
forward=(Path('deadfault/runtime/src/forward.cpp').read_text())
engine=(Path('deadfault/runtime/src/engine.cpp').read_text())
index=(Path('deadfault/hip/index.hip').read_text())
hdr=(Path('deadfault/include/halomesh_kernels.h').read_text())
# reuse original script caller(root) by executing it with modified test path
import importlib.util, sys
spec=importlib.util.spec_from_file_location('tdc', '/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate/runtime/tests/test_dist_index_caller.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
# note m.caller uses __file__ root arg; pass candidate root for source extraction (same as deadfault)
inc=m.caller(Path('/workspace/HaloMesh/work/d138/deadfault'))
Path('deadfault/index_caller.inc').write_text(inc)
PY2
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -DHM_TIER1_EAGER_FUSIONS=0 \
 -I "$PWD/deadfault" -I "$PWD/deadfault/runtime/src" -I "$PWD/deadfault/include" -I "$PWD/deadfault/runtime/include" -I "$PWD/deadfault/transport/include" -I "$PWD/deadfault/hip" \
 deadfault_test.cpp -o deadfault_test
./deadfault_test
