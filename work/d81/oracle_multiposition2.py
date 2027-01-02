import importlib.util, math, sys
from fractions import Fraction
sys.dont_write_bytecode = True
BASE = "/workspace/HaloMesh/work/d81"
spec = importlib.util.spec_from_file_location("f06_test", BASE + "/copies/f06/test_replay_gate.py")
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)

def fsum_ref(vals): return float(sum((Fraction(v) for v in vals), Fraction(0)))
def probs(vec):
    raw=[math.exp(x) for x in vec]; ps=math.fsum(raw); assert ps==fsum_ref(raw)
    sh=math.log(ps); return [math.exp(x-sh) for x in vec], sh
def support(vec,p,c):
    order=sorted(range(len(vec)), key=lambda i:(-vec[i],i)); sup=set(range(len(vec)))
    if c["top_k"]>0: sup &= set(order[:c["top_k"]])
    if c["top_p"]<1.0:
        total=sum((Fraction(x) for x in p),Fraction(0)); thr=Fraction(c["top_p"])*total; pref=Fraction(0); sel=set()
        for i in order:
            sel.add(i); pref+=Fraction(p[i])
            if pref>=thr: break
        sup &= sel
    if c["min_p"]>0.0:
        lim=Fraction(c["min_p"])*Fraction(max(p)); sup={i for i in sup if Fraction(p[i])>=lim}
    return sup
def metrics(lv,rv,c):
    lp,ls=probs(lv); rp,rs=probs(rv)
    diffs=[abs(float(Fraction(a)-Fraction(b))) for a,b in zip(lp,rp)]
    full=(max(diffs),0.5*fsum_ref(diffs))
    lss=support(lv,lp,c); rss=support(rv,rp,c)
    lm=fsum_ref([lp[i] for i in lss]); rm=fsum_ref([rp[i] for i in rss])
    ed=[]
    for i in range(len(lp)):
        lt=float(Fraction(lp[i])/Fraction(lm)) if i in lss else 0.0
        rt=float(Fraction(rp[i])/Fraction(rm)) if i in rss else 0.0
        ed.append(abs(float(Fraction(lt)-Fraction(rt))))
    return full, (max(ed),0.5*fsum_ref(ed),lss!=rss), lss, rss
def set_pos(ev,role,vecs,comp):
    for pi in (0,1):
        for rep in (0,1):
            obs=tr.obs_for(ev,role,pi,rep); pr=tr.prompt_for(tr.run_for(ev,role),pi)
            base=len(pr["prompt_token_ids"])
            obs["logprobs"]={"complete":True,"vocab_size":len(vecs[0]),
                "history_token_ids":list(pr["prompt_token_ids"])+list(comp),
                "positions":[{"prefix_offset":base+i,"logprobs":list(v)} for i,v in enumerate(vecs)]}
def ctrl(**kw):
    c={"temperature":0.7,"top_p":1.0,"top_k":0,"min_p":0.0,"stop":[],"presence_penalty":0.0,"frequency_penalty":0.0}; c.update(kw); return c
vecs_left=[
 [math.log(0.5),math.log(0.25),math.log(0.25)],
 [min(0.0,x-4e-7) for x in [math.log(0.2),math.log(0.3),math.log(0.5)]],
 [0.0,math.log(5e-7),math.log(5e-324)],
]
vecs_right=[
 [math.log(0.45),math.log(0.30),math.log(0.25)],
 [min(0.0,x-4e-7) for x in [math.log(0.18),math.log(0.32),math.log(0.5)]],
 [0.0,math.log(6e-7),math.log(5e-324)],
]
comp=[0,0,0]
for cc_kw in ({"min_p":0.2},{"top_p":0.6},{"top_k":2}):
    c=ctrl(**cc_kw)
    # verify emitted 0 in all supports
    valid=True
    for lv,rv in zip(vecs_left,vecs_right):
        lp,_=probs(lv); rp,_=probs(rv)
        valid &= (0 in support(lv,lp,c) and 0 in support(rv,rp,c))
    print("ctrl",cc_kw,"emitted0 valid both",valid)
    ev=tr.base_evidence(kind="sampled_diagnostic",vocab_size=3,prompt_token_sequences=([0,1],[1,0,1]),completion_ids=comp,sampling_controls=c)
    set_pos(ev,"baseline",vecs_left,comp); set_pos(ev,"candidate",vecs_right,comp)
    v=tr.verify(ev); cc=v.get("conditional_check")
    print(" status",v["status"],"reasons",v["reasons"])
    if cc:
        wmax=wtv=wemax=wetv=0.0; wsupp=0
        for lv,rv in zip(vecs_left,vecs_right):
            full,eff,_,_=metrics(lv,rv,c)
            wmax=max(wmax,full[0]); wtv=max(wtv,full[1]); wemax=max(wemax,eff[0]); wetv=max(wetv,eff[1]); wsupp+=4 if eff[2] else 0
        got=(cc["max_abs_probability_difference"],cc["max_total_variation_difference"],
             cc["max_effective_abs_probability_difference"],cc["max_effective_total_variation_difference"],
             cc["effective_support_mismatch_positions"])
        want=(wmax,wtv,wemax,wetv,wsupp)
        print(" got",got,"want",want,"match",got==want)
# greedy deterministic multi-position with rank collapse and shifted vectors
gv=[ [math.log(0.5),math.log(0.5)],
     [min(0.0,x-4e-7) for x in [math.log(0.6),math.log(0.4)]],
     [-2.0,-1.9999999999999998] ]
# Note [-2,-1.999...] raw sum ~0.27 invalid; use valid 3-token rank witness? vocab must consistent; use 3 tokens for all
# deterministic kind sampling_controls overrides temperature 0.0; completion ids [0,1,2]
dvec=[ [-2.0,-1.9999999999999998,-0.3156297512066176], [0.0,math.log(5e-7),math.log(5e-324)], [math.log(0.5),math.log(0.25),math.log(0.25)] ]
comp=[2,0,0]  # argmax per position: pos0 idx2, pos1 idx0, pos2 idx0
ev=tr.base_evidence(kind="deterministic",vocab_size=3,prompt_token_sequences=([0,1],[1,0,1]),completion_ids=comp,sampling_controls={})
set_pos(ev,"baseline",dvec,comp); set_pos(ev,"candidate",dvec,comp)
v=tr.verify(ev); print("deterministic multipos argmax status",v["status"],v["reasons"])
comp_bad=[0,0,0]
ev=tr.base_evidence(kind="deterministic",vocab_size=3,prompt_token_sequences=([0,1],[1,0,1]),completion_ids=comp_bad,sampling_controls={})
set_pos(ev,"baseline",dvec,comp_bad); set_pos(ev,"candidate",dvec,comp_bad)
v=tr.verify(ev); print("deterministic multipos bad pos0 status",v["status"],v["reasons"])
comp_bad2=[2,1,0]
ev=tr.base_evidence(kind="deterministic",vocab_size=3,prompt_token_sequences=([0,1],[1,0,1]),completion_ids=comp_bad2,sampling_controls={})
set_pos(ev,"baseline",dvec,comp_bad2); set_pos(ev,"candidate",dvec,comp_bad2)
v=tr.verify(ev); print("deterministic multipos bad pos1 status",v["status"],v["reasons"])
