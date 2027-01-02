import json, math
D=json.load(open('out/indep_counter.json'))['variants']
keys=list(D['stock'].keys())
CORE=['stage_plane_call','stage_weight','fetch_plane_call','fetch_weight','unpack_scale2',
      'act_load','act_scale_load','act_strip_write','act_scale_write','stage_act_call',
      'barrier','wmma_call','wmma_ops','tile_read','peaks_write','peaks_read']
def per(d, k=None):
    c=d['counts']; n=d['norm']
    return {x:c.get(x,0)/n for x in CORE}
def jobs_c(d):
    c=d['counts']; n=d['norm']
    return (c.get('jobs_k',0)+c.get('jobs_pre',0)+c.get('jobs_epi',0))/n
fails=[]
print("hazards non-zero:", [(v,k,len(D[v][k]['hazards'])) for v in D for k in keys if D[v][k]['hazards']][:5])
for k in keys:
    s,q5,q6=D['stock'][k],D['q05'][k],D['q06'][k]
    ps,p5,p6=per(s),per(q5),per(q6)
    cfg=s['cfg']; Rows=cfg['Rows']; Shared=cfg['Shared']; First=cfg['First']; Layout=cfg['Layout']; nlen=q6["length"]
    def eq(a,b,txt):
        if abs(a-b)>1e-9: fails.append((k,txt,a,b))
    eq(ps['wmma_ops'],p5['wmma_ops'],'wmma o5!=stock'); eq(p6['wmma_ops'],ps['wmma_ops'],'wmma o6!=stock')
    eq(ps['act_load'],p5['act_load'],'act o5'); eq(p6['act_load'],ps['act_load'],'act o6')
    eq(ps['stage_act_call'],p5['stage_act_call'],'actstage o5'); eq(p6['stage_act_call'],ps['stage_act_call'],'actstage o6')
    eq(p5['barrier'],p6['barrier'],'barrier q6!=q5')
    eq(p5['fetch_plane_call'],p6['fetch_plane_call'],'fetch q6!=q5')
    if 'tail' not in k:
        eq(jobs_c(q6),jobs_c(s),'jobs q6!=stock')
    else:
        if jobs_c(q6) > jobs_c(s) + 1e-9: fails.append((k,'tail jobs q6>stock-full',jobs_c(q6),jobs_c(s)))
    if Layout==0 and nlen==2:
        if First and not Shared and Rows==64: # phased
            for x in ('stage_plane_call','stage_weight','fetch_plane_call','fetch_weight','barrier','unpack_scale2'):
                eq(p6[x],p5[x],'phased unchanged '+x)
            eq(p6['stage_plane_call'],ps['stage_plane_call'],'phased stage stock')
        else:
            eq(p6['stage_plane_call']*2,p5['stage_plane_call'],'nonph stage half q05')
            eq(p6['stage_weight']*2,p5['stage_weight'],'nonph stagew half q05')
            eq(p6['stage_plane_call']*2,ps['stage_plane_call'],'nonph stage half stock')
            eq(p6['fetch_weight'],p5['fetch_weight'],'nonph fetch same q05')
            eq(p5['fetch_weight']*2,ps['fetch_weight'],'q05 fetch half stock')
        eq(p6['fetch_weight']*2,ps['fetch_weight'],'q06 fetch chain half stock')
    else:
        # compact or len 1: q06 core identical to stock except chain_len/tile? compare counts
        for x in ['stage_plane_call','stage_weight','fetch_plane_call','fetch_weight','unpack_scale2',
                  'act_load','act_scale_load','act_strip_write','act_scale_write','stage_act_call',
                  'barrier','wmma_call','wmma_ops','tile_read','peaks_write','peaks_read']:
            eq(p6[x],ps[x],'singleton stock diff '+x)
print("assertion failures:",len(fails))
for f in fails[:20]: print("  FAIL",f)

print("\n== selected per-tile work + payload bytes ==")
sel=[k for k in keys if k.endswith('/full') or k.endswith('/tail')]
sel=[k for k in sel if any(t in k for t in [
 'routed F r32 padded split','routed S r32 padded wide2','routed F r64 padded phased /full',
 'routed F r64 padded phased tailK','routed S r64 padded /full','routed F r32 compact128',
 'routed F r32 compact64','routed F r64 compact64 (guard)','shared F r64 padded full',
 'shared F r64 padded rowtail','shared S r64 padded rowtail','shared F r64 compact128',
 'shared S r64 compact128','shared F r64 padded len1','routed F r64 padded u2 /full'])]
for k in sel:
    print("\n"+k)
    for nm in ('stock','q05','q06'):
        d=D[nm][k]; c=d['counts']; n=d['norm']; cfg=d['cfg']
        Rows=cfg['Rows']; Shared=cfg['Shared']; First=cfg['First']; Layout=cfg['Layout']
        loaders=2 if ((not Shared) and Layout==2) else 4
        depth=loaders//2 if Shared else loaders
        workers=128 if (Rows<=32 and Layout!=0) else 256
        bn=128 if ((not First) and Layout==0 and Rows<=32) else 64
        active=min(workers,bn*loaders)
        wbytes=68*bn+(32 if Layout==0 else 0)
        abytes=depth*68*Rows
        panel=d['counts'].get('stage_plane_call',0)/n*wbytes
        actb=d['counts'].get('stage_act_call',0)/n*abytes
        fetchb=d['counts'].get('fetch_weight',0)/n*active*16
        p=per(d)
        print(" %-5s len%d rows%-8s panel=%7.0fB act=%7.0fB fetch=%7.0fB stagePl=%5.1f stageW=%5.1f fetchW=%5.1f "
              "bar=%5.1f wmmaOps=%5.1f jobs=%4.1f unpack=%4.1f" %
              (nm,d["length"],str(d["rows"]),panel,actb,fetchb,p["stage_plane_call"],p["stage_weight"],p["fetch_weight"],
               p['barrier'],p['wmma_ops'],jobs_c(d),p['unpack_scale2']))
