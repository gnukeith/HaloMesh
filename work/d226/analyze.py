#!/usr/bin/env python3
import statistics, collections, sys
rows_scen=[]; rows_arm=[]
for line in open('results.txt'):
    p=line.rstrip('\n').split('\t')
    if p[0]=='SCEN':
        rows_scen.append(dict(seed=int(p[1]),S=int(p[2]),pat=p[3],runs=int(p[4]),C1=int(p[5]),C2=int(p[6]),C3=int(p[7]),C4=int(p[8]),j4=int(p[9]),j2=int(p[10]),j1=int(p[11]),ov=float(p[12]),merged=int(p[13]),sched=float(p[14])))
    elif p[0]=='ARM':
        rows_arm.append(dict(seed=int(p[1]),S=int(p[2]),pat=p[3],arm=int(p[4]),mn=float(p[5]),med=float(p[6]),mx=float(p[7]),bad=int(p[8]),pf=int(p[9]),nib=int(p[10]),scale=int(p[11]),rcols=int(p[12]),nsect=int(p[13]),ssect=int(p[14]),raw=int(p[15]),uniq=int(p[16]),fma=int(p[17]),need=int(p[18]),bits=int(p[19]),union=int(p[20]),lds=int(p[21]),stin=int(p[22]),stcopy=int(p[23]),sty=int(p[24]),listb=int(p[25]),sops=int(p[26]),actb=int(p[27]),planb=int(p[28]),ghash=int(p[29]),gprobe=int(p[30]),gcmp=int(p[31]),groups=int(p[32]),sgroups=int(p[33]),sentries=int(p[34]),groupb=int(p[35]),recop=int(p[36]),recb=int(p[37]),chk=int(p[38])))
by=lambda S,pat,arm: [r for r in rows_arm if r['S']==S and r['pat']==pat and r['arm']==arm]
print('patterns by S (sum over 3 seeds): runs C1/C2/C3/C4 jobs4/2/1 pair_ov%; timing median-ms scan/skip/grouped/panel and ratio to scan; nibble saves vs scan; grouped shared entries; panel nibble save')
for S in [1,2,4,8,16]:
  for pat in ['unrelated','identical','p25','p50','p75']:
    sc=[r for r in rows_scen if r['S']==S and r['pat']==pat]
    runs=sum(r['runs'] for r in sc); c1=sum(r['C1'] for r in sc); c2=sum(r['C2'] for r in sc); c3=sum(r['C3'] for r in sc); c4=sum(r['C4'] for r in sc)
    j4=sum(r['j4'] for r in sc); j2=sum(r['j2'] for r in sc); j1=sum(r['j1'] for r in sc); ov=statistics.mean(r['ov'] for r in sc) if S>1 else -1
    arms=[]
    for a in range(4):
      ar=[r for r in rows_arm if r['S']==S and r['pat']==pat and r['arm']==a]
      arms.append(ar)
    med=[statistics.mean(r['med'] for r in ar) for ar in arms]
    nib=[sum(r['nib'] for r in ar) for ar in arms]
    scale=[sum(r['scale'] for r in ar) for ar in arms]
    sentry=sum(r['sentries'] for r in arms[2]); sgrp=sum(r['sgroups'] for r in arms[2]); grp=sum(r['groups'] for r in arms[2])
    p_save=100.0*(nib[0]-nib[3])/nib[0] if nib[0] else 0
    g_save=100.0*(nib[0]-nib[2])/nib[0] if nib[0] else 0
    print(f"S={S:2d} {pat:9s} runs={runs:3d} C={c1}/{c2}/{c3}/{c4} j={j4}/{j2}/{j1} ov={ov:5.1f}% "
          f"t(ms)={med[0]:7.2f}/{med[1]:7.2f}/{med[2]:7.2f}/{med[3]:7.2f} "
          f"r={1:.2f}/{med[1]/med[0]:.2f}/{med[2]/med[0]:.2f}/{med[3]/med[0]:.2f} "
          f"nibsave%g={g_save:5.1f} p={p_save:5.1f} scale{int(scale[0]/1000)}/{int(scale[3]/1000)}KB "
          f"grp {sgrp}/{grp} sharedEnt={sentry} panelSaveB={nib[0]-nib[3]}")
# Detailed per-seed for S=4/16 selected patterns
print('\nDETAIL S=4,16 by seed/pattern: scan/skip/grouped/panel med ms, grouped shared entries, panel save B, scale save B, staging+list B, schedule ms')
for S in [4,16]:
  for seed in [37,1371,239]:
    for pat in ['unrelated','identical','p25','p50','p75']:
      sc=[r for r in rows_scen if r['S']==S and r['pat']==pat and r['seed']==seed][0]
      ars=[[r for r in rows_arm if r['S']==S and r['pat']==pat and r['seed']==seed and r['arm']==a][0] for a in range(4)]
      print(f"S={S:2d} seed={seed:4d} {pat:9s} med={ars[0]['med']:.2f}/{ars[1]['med']:.2f}/{ars[2]['med']:.2f}/{ars[3]['med']:.2f} "
            f"nibsaveG={ars[0]['nib']-ars[2]['nib']} nibsaveP={ars[0]['nib']-ars[3]['nib']} scaleSaveP={ars[0]['scale']-ars[3]['scale']} "
            f"grpShared={ars[2]['sentries']} panelJobs={sc['j4']}/{sc['j2']}/{sc['j1']} stageCopy={ars[3]['stcopy']} list={ars[3]['listb']} sched={sc['sched']*1000:.1f}us")
# overall timing spread per arm
print('\nOverall arm medians across 300 scenario-seed-pattern cells:')
for a in range(4):
  ar=[r for r in rows_arm if r['arm']==a]
  spreads=[(r['mx']-r['mn'])/r['med']*100 if r['med'] else 0 for r in ar]
  print(f"arm={a} cells={len(ar)} sum_med_ms={sum(r['med'] for r in ar):.2f} min/med/max cells={min(r['med'] for r in ar):.3f}/{statistics.median(r['med'] for r in ar):.3f}/{max(r['med'] for r in ar):.3f} mean_spread%={statistics.mean(spreads):.2f} max_spread%={max(spreads):.2f}")
# Pair overlap realized unrelated vs p patterns
print('\nRealized pairwise overlap % by pattern (S>=2, mean over seeds/S):')
for pat in ['unrelated','identical','p25','p50','p75']:
  vals=[r['ov'] for r in rows_scen if r['pat']==pat and r['S']>=2]
  print(pat, f"{statistics.mean(vals):.2f}%", "min/max", f"{min(vals):.2f}/{max(vals):.2f}")
# Panels/jobs totals
print('\nTotals: runs',sum(r['runs'] for r in rows_scen),'C2+',sum(r['C2']+r['C3']+r['C4'] for r in rows_scen),'jobs4/2/1',sum(r['j4'] for r in rows_scen),sum(r['j2'] for r in rows_scen),sum(r['j1'] for r in rows_scen))
