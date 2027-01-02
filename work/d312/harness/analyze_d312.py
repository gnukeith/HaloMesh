#!/usr/bin/env python3
import glob,statistics,collections,sys
def load(pattern):
    rows=collections.defaultdict(list); pairs=collections.defaultdict(dict)
    for p in sorted(glob.glob(pattern)):
        base=p.split('/')[-1]
        if '_L' in base:
            arm=base.split('_')[0]; L=base.split('_L')[1].split('_')[0]; r=base.rsplit('_r',1)[1].split('.')[0]
        else:
            arm=base.split('_')[0]; L=base.split('_qd')[1].split('_')[0]; r=base.rsplit('_r',1)[1].split('.')[0]
        for line in open(p):
            if not line.startswith('time '): continue
            kv=dict(t.split('=',1) for t in line.split() if '=' in t)
            rows[(L,kv['case'],arm)].append(kv)
            pairs[(L,r,kv['case'],kv['rep'])][arm]=kv
    return rows,pairs
def med(v,k):
    return int(statistics.median(int(x.get(k,0)) for x in v))
rows,pairs=load(sys.argv[1])
cols=['first_submit_ns','first_consumed_ns','chunk0_vnow_ns','host_ns','wall_ns','vnow_ns','subs','bytes','vec_bytes','retire_entries','retire_cap','page_used','page_reserved','page_slots','early_copy_bytes','early_subs','early_sub_bytes','final_copy_bytes','alloc_count','alloc_bytes','peak_rss_kb']
cases=['cold512','cold8192','bound512','bound8192','dup512','dup8192','dupx8192','collide8192','evict8192','capcross8192','faralias8192','allsame512','early512_c64','hitmix8192']
arms=['orig','combined','d274','futuse']
print("=== MEDIANS (all reps incl rep0) ===")
for L in sorted(set(k[0] for k in rows)):
  for c in cases:
    for a in arms:
      v=rows.get((L,c,a),[])
      if not v: continue
      print(f"MED L={L:6s} {c:13s} {a:8s} n={len(v)} "+" ".join(f"{k}={med(v,k)}" for k in cols))
print("\n=== PAIRED RATIOS futuse / base (rounds, rep0 cold & rep1 warm) ===")
for L in sorted(set(k[0] for k in pairs)):
  for rep in ('0','1'):
    for base in ('combined','d274'):
      print(f"--- L={L} rep={rep} futuse/{base} ---")
      for c in cases:
        data=[]
        for (ll,r,cc,rr),d in pairs.items():
          if ll==L and rr==rep and cc==c and 'futuse' in d and base in d:
            data.append((d[base],d['futuse']))
        if not data: continue
        def rat(m):
          vals=sorted(int(f[m])/max(1,int(b[m])) for b,f in data)
          return f"{statistics.median(vals):.3f}[{vals[0]:.3f},{vals[-1]:.3f}]"
        sb=int(statistics.median(int(b['subs']) for b,f in data)); sf=int(statistics.median(int(f['subs']) for b,f in data))
        print(f"{c:13s} fs={rat('first_submit_ns')} fc={rat('first_consumed_ns')} ch0={rat('chunk0_vnow_ns')} host={rat('host_ns')} wall={rat('wall_ns')} vnow={rat('vnow_ns')} allocB={rat('alloc_bytes')} vecB={rat('vec_bytes')} subs {sb}->{sf}")
