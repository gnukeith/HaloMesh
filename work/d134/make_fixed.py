#!/usr/bin/env python3
# Recreate fixed/src from pinned/candidate: only two compile unblockers (namespace include, ran_mask decl).
import pathlib, shutil
pin=pathlib.Path('/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y15/candidate/runtime/src')
out=pathlib.Path('fixed/src')
shutil.rmtree(out.parent,ignore_errors=True); out.mkdir(parents=True)
for f in pin.iterdir():
    if f.is_file(): shutil.copy(f,out/f.name)
p=out/'dspine2_greedy_tail.hpp'; s=p.read_text()
assert 'namespace hmrt {\n\n' in s and '\n}  // namespace hmrt\n' in s
s=s.replace('namespace hmrt {\n\n','',1).replace('\n}  // namespace hmrt\n','\n',1); p.write_text(s)
p=out/'dspine2.cpp'; s=p.read_text()
a='        // 4. Score locally owned Top-1024 candidates and select y_j on host.  Greedy gathers\n'
b='        const uint32_t ran_mask = active_mask;\n        // 4. Score locally owned Top-1024 candidates and select y_j on host.  Greedy gathers\n'
assert s.count(a)==1 and s.count('        const uint32_t ran_mask = active_mask;\n        local_agree = {};')==1
s=s.replace(a,b,1).replace('        const uint32_t ran_mask = active_mask;\n        local_agree = {};','        local_agree = {};',1)
p.write_text(s)
