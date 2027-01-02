#!/usr/bin/env python3
# Extract real y15 candidate host functions into src_extract.inc (brace-matched).
import pathlib, re
ROOT=pathlib.Path('/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y15')
src=(ROOT/'candidate/runtime/src/dspine2.cpp').read_text()
def fn(name):
    i=src.index(name)
    j=src.index('{',i)
    d=0
    for k in range(j,len(src)):
        if src[k]=='{': d+=1
        elif src[k]=='}':
            d-=1
            if d==0: return src[i:k+1]
    raise SystemExit('unbalanced '+name)
out=[]
out.append('inline uint64_t dspine2_mix64(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31; return x; }')
out.append(fn('hm_engine_status_t dspine2_select_token('))
out.append(fn('hm_engine_status_t dspine2_agree_error_and_payload('))
pathlib.Path('src_extract.inc').write_text('\n\n'.join(out)+'\n')
print('extracted lines', sum(x.count('\n') for x in out))
