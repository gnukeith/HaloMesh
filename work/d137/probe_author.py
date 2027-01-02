import importlib.util, sys, json, traceback
spec=importlib.util.spec_from_file_location("ac","q06_counter.py")
ac=importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)
pin='/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q05'
q06='/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q06/candidate/hip/linear.hip'
panel=ac.panel_values(pin); rule=ac.panel_depth_rule(pin)
vs={n:ac.Variant(n,p) for n,p in [('stock',pin+'/base/hip/linear.hip'),('q05',pin+'/candidate/hip/linear.hip'),('q06',q06)]}
for v in vs.values(): v.panel_depth_rule=rule
out=[]
for label,cfg0 in ac.CONFIGS:
    cfg=dict(cfg0,k=5120,hidden=4096)
    row={'label':label}
    for nm,v in vs.items():
        try:
            ch=ac.chain_for(v,cfg,panel); L=min(ch,2)
            sim=ac.Sim(v,cfg,ch,L,panel); ev=sim.run()
            tot,per=ac.summarize(ev,L); hz=ac.hazards(ev)
            row[nm]={'chain':ch,'wmma_per_tile':per['wmma'],'stage_per_tile':per['stage'],
                     'jobs_per_tile':per['jobs'],'hazards':len(hz),
                     'first_hazard':hz[0] if hz else None}
        except Exception as e:
            row[nm]={'error':str(e)}
    out.append(row)
    print(label)
    for nm in ('stock','q05','q06'):
        d=row[nm]
        if 'error' in d: print('  %-5s ERROR %s' % (nm,d['error']))
        else: print('  %-5s chain=%s wmma/tile=%s stage/tile=%s jobs/tile=%s hazards=%d %s'%(nm,d['chain'],d['wmma_per_tile'],d['stage_per_tile'],d['jobs_per_tile'],d['hazards'],d['first_hazard']))
json.dump(out,open('out/author_probe.json','w'),indent=1,default=str)
