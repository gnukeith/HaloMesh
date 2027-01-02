#!/usr/bin/env python3
"""Run E06's own controls against metadata-only tensor reconstruction.

E06's test_e06.py calls build_inventory(), whose read_headers() would open
cycle/public/flash/*.bin. This reviewer does not have those header files in its
allowed input set, so patch read_headers to use index.json + params.json before
executing E06's untouched controls.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path("/workspace/HaloMesh")
REVIEW = Path("/tmp/hm-delivery-study.CoKUaGGX/review")
PUBLIC = REVIEW / "cycle/public"
E06_DIR = REVIEW / "cycle/e06"
OWN_WORK = ROOT / "work/d91"
sys.path.insert(0, str(E06_DIR))
sys.path.insert(0, str(OWN_WORK))

import ml5_meta  # noqa: E402

meta = ml5_meta.build_tensor_meta(PUBLIC)
import e06_inventory as inv_mod  # noqa: E402

inv_mod.read_headers = lambda _dir: {
    name: inv_mod.Tensor(name, dtype, shape, nbytes)
    for name, (dtype, shape, nbytes) in meta.items()
}
import test_e06  # noqa: E402

raise SystemExit(test_e06.main())
