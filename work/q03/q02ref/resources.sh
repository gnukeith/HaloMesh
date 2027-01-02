#!/bin/bash
set -euo pipefail
export PATH="/usr/lib64/rocm/llvm/bin:$PATH"
ulimit -f 32768
object=$1
tag=$2
llvm-objcopy --only-section=.hip_fatbin -O binary "$object" "$tag.bundle"
clang-offload-bundler --type=o --unbundle --input="$tag.bundle" --targets=hipv4-amdgcn-amd-amdhsa--gfx1151 --output="$tag.co"
llvm-readelf -n "$tag.co" | llvm-cxxfilt >"$tag.notes"
python3 -B - "$tag" <<'PY'
from pathlib import Path
import collections,re,sys
tag=sys.argv[1]
d=[]
for part in Path(tag+'.notes').read_text().split('  - .args:')[1:]:
    v=dict(re.findall(r'^    \.(\w+): +([^\n]+)',part,re.M))
    info=tuple(int(v[k]) for k in ('private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','vgpr_count','group_segment_fixed_size'))
    if 'grouped_project' in v['name'] or any(info[:3]):
        d.append((*info,v['name']))
if not d:raise RuntimeError("no kernels found")
print('scratch_B,vgpr_spills,sgpr_spills,vgprs,LDS_B,symbol')
for x in d:print(*x,sep=',')
print(tag,'families',len(d),'scratch',sum(t[0]>0 for t in d),'register_spill',sum(any(t[1:3]) for t in d),'max scratch bytes',max(t[0] for t in d),file=sys.stderr)
PY
