import indep_counter as ic, json
shapes={l:c for l,c,_,_ in [(x[0],x[1],x[2],x[3]) for x in ic.shape_matrix()]}
pick=['routed F r32 padded split','routed S r32 padded wide2','routed F r64 padded phased',
      'routed F r16 compact128 narrow','routed F r64 compact64 (guard)','shared F r64 padded full',
      'shared S r64 padded rowtail','shared F r64 padded len1']
vs={n:ic.Variant(n,p) for n,p in [('stock','base_linear.hip'),('q05','q05_linear.hip'),('q06','cand_linear.hip')]}
out={}; fails=[]
for label in pick:
    cfg=shapes[label]
    L=1 if 'len1' in label else (2 if cfg['Layout']==0 else 1)
    rows=ic.rows_for(cfg,L)
    sig={}
    for nm,v in vs.items():
        r=ic.Run(v,cfg,L,rows,None,u2=False,chain=L); r.run()
        # arithmetic trace per C: ordered wmma (q,b,z,buf,is_cols) and reads
        perC={}
        for e in r.events:
            if e['kind']=='wmma':
                perC.setdefault(e['C'],[]).append((e['buf'],e['is_cols'],e['q'],e['b'],e['z']))
        sig[nm]=perC
        if r.hazards()[0]: fails.append((label,nm,'hazard',r.hazards()[0][:2]))
    # q05/q06 per-C traces must equal each other and stock C=0 trace
    for C in range(L):
        base=sig['stock'][0]
        for nm in ('q05','q06'):
            if sig[nm].get(C)!=base: fails.append((label,nm,'C%d trace differs'%C))
    out[label]={'perC_lens':{nm:[len(sig[nm].get(c,[])) for c in range(L)] for nm in sig},
                'rows':rows,'L':L,'equal':True}
    print(label,'rows',rows,'L',L,'wmma/C lens',{nm:[len(sig[nm].get(c,[])) for c in range(L)] for nm in sig})
print('failures:',fails)
json.dump({'shapes':out,'failures':fails},open('out/order_proof.json','w'),indent=1)
