#!/usr/bin/env python3
import pathlib, shutil, subprocess, os, sys
D=pathlib.Path('.').resolve()
FIX=D/'fixed/src'
P=pathlib.Path('/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y15/candidate')
mutants={
 'M1_canon_raw_v':('dspine2_greedy_tail.hpp',
   'const float a = owner == 0u ? v : 0.0f;\n    const float b = owner == 1u ? v : 0.0f;\n    const float c = owner == 2u ? v : 0.0f;\n    return dspine2_rank_add(dspine2_rank_add(a, b), c);',
   '(void)owner; return v;'),
 'M2_owner_offbyone':('dspine2_greedy_tail.hpp',
   'if (id >= off[r] && id - off[r] < rows[r]) return int(r);',
   'if (id > off[r] && id - off[r] < rows[r]) return int(r);'),
 'M3_pack_reverse':('dspine2_greedy_tail.hpp',
   'dst[n++] = scores[c];',
   'if (expect_count) dst[expect_count - 1u - n] = scores[c]; ++n;'),
 'M4_recon_invalid_zero':('dspine2_greedy_tail.hpp',
   'if (id >= uint32_t(kVocab)) {\n                orow[c] = -INFINITY;',
   'if (id >= uint32_t(kVocab)) {\n                orow[c] = 0.0f;'),
 'M5_active_ignore_mask':('dspine2_greedy_tail.hpp',
   'return ((ran_mask >> b) & 1u) != 0u && j < target_k[b];',
   'return j < target_k[b];'),
 'M6_digest_no_view':('dspine2_greedy_tail.hpp',
   'mix(view.off[r]);\n        mix(view.rows[r]);',
   '(void)r;'),
 'M7_local_src_shift':('dspine2_greedy_tail_engine.hpp',
   'full.data() + plan.offsets[me] / sizeof(float)',
   'full.data() + plan.offsets[me] / sizeof(float) + 1'),
 'M8_recon_drop_used_check':('dspine2_greedy_tail.hpp',
   'for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)\n        if (used[r] != plan.count[r]) return HM_ENGINE_E_PROTOCOL;',
   '(void)used;'),
 'M9_pack_expect_no_check':('dspine2_greedy_tail.hpp',
   'return n == expect_count ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;',
   '(void)expect_count; return HM_ENGINE_OK;'),
 'M10_partition_overlap_ok':('dspine2_greedy_tail_engine.hpp',
   'if (a0 < b1 && b0 < a1) return false; // overlap: stock would sum two contributions',
   '(void)a0;(void)a1;(void)b0;(void)b1; // overlap allowed mutant'),
 'M11_inactive_nonzero':('dspine2_greedy_tail.hpp',
   'if (!active) {\n                orow[c] = 0.0f;',
   'if (!active) {\n                orow[c] = 1.0f;'),
}
env=dict(os.environ); env['PYTHONDONTWRITEBYTECODE']='1'; env['TMPDIR']=str(D/'tmp')
os.makedirs(D/'tmp',exist_ok=True)
for name,(f,a,b) in mutants.items():
    md=D/'mut'/name; shutil.rmtree(md,ignore_errors=True); md.mkdir(parents=True)
    for h in ['dspine2_greedy_tail.hpp','dspine2_greedy_tail_engine.hpp']:
        shutil.copy(FIX/h, md/h)
    s=(md/f).read_text()
    if s.count(a)<1: print('MISSING',name); continue
    (md/f).write_text(s.replace(a,b,1))
    cmd=['clang++','-std=c++20','-O2','-DNDEBUG','-Wno-unused-function','-Wno-unused-parameter','-Wno-sign-compare','-Wno-unused-variable',
         '-fno-fast-math','-ffp-contract=off',f'-I{md}',f'-I{FIX}',f'-I{D}',
         f'-I{P}/runtime/include',f'-I{P}/include',f'-I{P}/transport/include',f'-I{P}/transport/src',
         str(D/'checks.cpp'),'-pthread','-o',str(md/'checks')]
    c=subprocess.run(cmd,capture_output=True,text=True,env=env)
    if c.returncode:
        print(f'{name}: COMPILE_FAIL {c.stderr.splitlines()[:2]}'); continue
    try:
        r=subprocess.run([str(md/'checks')],capture_output=True,text=True,timeout=30,env=env)
        first=[ln for ln in (r.stderr+r.stdout).splitlines() if ln.startswith('FAIL')]
        tail=(r.stdout.strip().splitlines() or [''])[-1]
        print(f'{name}: rc={r.returncode} fails={first[:2]} summary={tail}')
    except subprocess.TimeoutExpired:
        print(f'{name}: TIMEOUT (caught)')
