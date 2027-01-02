#!/usr/bin/env python3
"""Local copy of cycle/quotas/extract.py with y pinned explicitly at cycle/pinned/y10.

Only the pin path and the output directory are changed; the line ranges, the
#line directives and the fixture-type substitution are byte-identical to the
quotas lane. Never edits any input.
"""
from pathlib import Path
import hashlib, sys

root = Path(__file__).resolve().parent
pin = Path('/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y10')
variant = sys.argv[1] if len(sys.argv) > 1 else 'candidate'
if variant not in ('candidate', 'base'):
    raise SystemExit('variant must be candidate or base')
out = root / ('inc_' + variant)
out.mkdir(exist_ok=True)

def same(p, digest):
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(p)

same(pin/'manifest.sha256', 'f17fe1c0506c20d61db0576af0c5767034011b764e0912ee3e51a11c0540a394')
same(pin/'candidate.patch','50affcf7d034bac69f3f7b73a5ebc7c10c11db42ce6a23211d7507779e73697b')
for line in (pin/'manifest.sha256').read_text().splitlines():
    sha,name = line.split('  ')
    same(pin/name,sha)
src = pin/variant/'runtime/src'
def lines(file, start, end):
    data = ''.join((src/file).read_text().splitlines(True)[start-1:end])
    return f'#line {start} "{file}"\n' + data
def s(a,b): return lines('spec.cpp',a,b)
def d(a,b): return lines('dspine2.cpp',a,b)
def e(a,b): return lines('engine.cpp',a,b)
def h(a,b): return lines('runtime_internal.hpp',a,b)
def bound(text):
    return text.replace('Engine &','Fixture &').replace('DraftRunner &','FixtureRunner &')
# Substitute only the fixture type at function boundaries. Compile the production
# header for the slot, plan, row, quota, sampling, step and budget structures.
(out/'types.inc').write_text(h(1515,1520))
(out/'logic.inc').write_text(bound(s(12,19)+s(944,1076)+s(24,38)+s(188,216)+d(428,469)+s(1096,1472)+e(1692,1730)))
(out/'slotplan.inc').write_text(e(1870,1896))
(out/'payload.inc').write_text(d(1533,1534)+d(1754,1757)+d(1771,1772))
(out/'length.inc').write_text(d(39,40))
print('extracted', variant, 'into', out)
