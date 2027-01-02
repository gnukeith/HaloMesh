#!/usr/bin/env python3
"""mf8: run D165's pinpoint mutations against a chosen producer tree.

Reuses d165/mutate.py verbatim (its mutation list and the unchanged d165 oracle);
only the tree under test and the output directory are redirected, because the
input tree's own out/ directory is read-only for this assignment.

usage: mf8_mutations.py <tree>
"""
import os, sys

D165 = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/d165"
sys.path.insert(0, D165)
import mutate  # noqa: E402  (unchanged input)

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREE = sys.argv[1] if len(sys.argv) > 1 else "mf8"
mutate.OUT = os.path.join(W, "out")
_orig = mutate.load
mutate.load = lambda tree, case: _orig(TREE, case)
sys.exit(mutate.main())
