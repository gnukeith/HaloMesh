"""Synthetic device-free tests for unchanged b8 SSE and the producer interval inverse."""
from pathlib import Path
import runpy,hashlib,json,copy,random
p=Path(__file__).resolve().parent
assert __debug__
m=runpy.run_path(str(p/'meter.py'))
src=p.parents[1]/'lab/solo-200/issuer.py'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='11537eb8f268769c29d73f6088327087e6ab367f580dda693b2b3c04646f08ce'
Metrics=runpy.run_path(str(src))['Metrics']
model=m['model'];parse=m['metrics'];N=131072;ns=10**9
def frame(delta=None,reason=None,usage=None,ident='x',model=model):
    row=dict(id=ident,created=5,model=model,object='chat.completion.chunk',usage=usage,choices=[] if usage else [dict(index=0,delta=delta,finish_reason=reason)])
    return b'data: '+json.dumps(row,separators=(',',':')).encode()
role=frame(dict(role='assistant',content=''))
text=frame(dict(content='test'));hide=frame(dict(reasoning_content='abc'))
keep=b': keepalive';finish=frame({},'stop');done=b'data: [DONE]'
def usage(n,cache=0,x=N,r=0):
    return frame(usage=dict(prompt_tokens=x,completion_tokens=n,total_tokens=x+n,
        prompt_tokens_details=dict(cached_tokens=cache),completion_tokens_details=dict(reasoning_tokens=r)))
def read(tr,times=None,end=23*ns):
    s=m['Stream'](ns);s.opened(ns+1)
    if times is None:times=[22*ns+j for j in range(len(tr))]
    for raw,t in zip(tr,times,strict=True):s.frame(raw,ns+t)
    s.close(ns+end);s.report();return s
def pair(n=401,d=20*ns,tt=2000,el=None):
    u=Metrics();before=parse(u.render());u.record_prefix_lookup(-1,False,0)
    if el is None:el=tt+d//1000000
    u.record(user_id=7,model=model,input_tokens=N,output_tokens=n,ttft_ms=tt,tps_x1000=n*10**6//el,
        decode_x1000=(n-1)*10**12//d,cache_hit_tokens=0,armor_opt_out=False)
    return before,parse(u.render())
def trial(s,b=None,a=None):
    if b is None:b,a=pair()
    return m['single'](b,a,s,7)
rejects=0
def bad(func,*args):
    global rejects
    try:func(*args)
    except (ValueError,KeyError,TypeError,UnicodeDecodeError,IndexError):rejects+=1;return
    raise AssertionError('invalid sample admitted case '+str(rejects))
def fail(tr):trial(read(tr))
ok=[role,hide,text,keep,text,finish,usage(401,r=3),done]
s=read(ok,[5,2*ns,3*ns,16*ns,22*ns,22*ns,22*ns+2,22*ns+3])
v=trial(s)
assert v['decode_ns_bounds'][1]==20*ns and v['post_first_millitokens_s_floor']==20000
assert v['output']==401 and v['client']['keepalives']==1 and not v['qualifies']
assert v['client']['channels']['visible']['gaps']==dict(n=1,longest_ns=19*ns)
assert v['client']['channels']['reasoning']['first_ns']==2*ns
assert 'abc' not in str(v['client']['deliveries']) and 'test' not in str(v['client']['deliveries'])
for f in ([],[role],ok[:-1],ok[1:],ok+[done],[role,hide,finish,usage(401),done],
          [role,text,done],[role,keep,text,finish,usage(401),usage(401),done]):bad(fail,f)
for x in [role,b'bad',b'data: {}',b'data: []',b'data: {"error":23}',b'data: {"x":1,"x":2}',
          b'data: NaN',b'data: {"x":1e400}',b'data: \xff',frame(dict(content='b'),ident='q'),
          frame(dict(content='b'),model='q'),frame(dict(content=1)),frame(None,'stop'),
          frame(dict(content='x',reasoning_content='y')),frame({},'length')]:
    bad(fail,[role,x,text,finish,usage(401),done])
for u in [usage(400),usage(401,1),usage(401,x=N-1),usage(401,r=402),usage(1),usage(0),usage(8193),usage(401.0),usage(401,False)]:
    bad(fail,[role,text,finish,u,done])
bad(fail,[role,text,frame({},'length'),usage(401),done])
bad(read,ok,[1,2,3,4,3,6,7,8])
for seq in ([role,text,frame({},'tool_calls'),usage(401),done],[role,text,finish,keep,usage(401),done]):
    bad(fail,seq)
def call(name='read_dataset',id='job'):
    return frame(dict(tool_calls=[dict(index=0,type='function',id=id,function=dict(name=name,arguments=''))]))
def args(x):return frame(dict(tool_calls=[dict(index=0,function=dict(arguments=x))]))
ts=frame({},'tool_calls')
a=trial(read([role,call(),args('{'),args('}'),ts,usage(401),done]))
assert a['client']['channels']['validated_action']['events']==1
for f in [[call(),args('[]')],[call(),args('{')],[call(),args('{"a":0,"a":0}')],[args('{}')],[call('x'),args('{}')],[call(),call()]]:
    bad(fail,[role,*f,ts,usage(401),done])
b,a=pair();bad(trial,s,a,a)
for k in ('requests','input_tokens','output_tokens','armor_opt_outs','prefix_lookups','prefix_cache_hits'):
    y=copy.deepcopy(a);y['int']['halomesh_'+k+'_total']+=1;bad(trial,s,b,y)
for what in ['per_user','per_model']:
    y=copy.deepcopy(a);y[what]['extra']={};bad(trial,s,b,y)
for what in ['input_tokens','output_tokens','requests']:
    y=copy.deepcopy(a);y['per_user'][7][what]+=1;bad(trial,s,b,y)
for what in ['min','avg','max']:
    y=copy.deepcopy(a);y['milli']['halomesh_decode_tokens_per_second_'+what]+=1;bad(trial,s,b,y)
bad(trial,s,*pair(tt=5000));bad(trial,s,*pair(el=21000));bad(trial,s,*pair(el=24999))
bad(parse,'');bad(parse,Metrics().render()+'halomesh_requests_total 0\n')
bad(m['strict'],'{"x":1e400}')
bad(fail,[role,text,frame([],'stop'),usage(401),done])
bad(fail,[role,frame({'content':'x'}).replace(b'"usage":null,',b''),finish,usage(401),done])
bad(fail,[role,text,finish,usage(401).replace(b'"choices":[]',b'"choices":[],"error":null'),done])
bad(trial,read(ok,[3*ns+j for j in range(len(ok))]),*pair())
assert m['qstats'](range(1,101))==dict(n=100,longest_ns=100,p50_ns=50,p95_ns=95,p99_ns=99)
rng=random.Random(104)
for _ in range(512):
    n=rng.randint(100,8191);d=rng.randint(ns,1300*ns);tt=rng.randint(10,2000)
    e=tt+d//1000000+rng.randrange(100)
    z=trial(read([role,text,finish,usage(n),done],[5,tt*10**6+1,(e+1)*10**6,(e+1)*10**6,(e+1)*10**6],end=(e+2)*10**6),*pair(n,d,tt,e))
    assert z['decode_ns_bounds'][0]<=d<=z['decode_ns_bounds'][1] and z['total_producer_ms_bounds'][0]<=e<=z['total_producer_ms_bounds'][1]
print('meter pass',rejects,'negative checks, 512 exact interval inversions, sparse and tool channel controls')
assert v['screen_rate_milli_floor']==20000 and v['rate_withheld']==[]
assert v['producer_ttft_ns_bounds']==[2000000000,2000999999]
assert v['total_producer_ns_bounds'][0]<=22000000000<=v['total_producer_ns_bounds'][1]
def bounded(n,d,tt=1):
    ms=max(1,tt+d//1000000)
    events=[role,text,finish,usage(n),done]
    s=read(events,[1,tt*10**6+5,*[(ms+2)*10**6]*3],(ms+3)*10**6)
    return trial(s,*pair(n,d,tt,ms))
for d in (7,999999,5000000,9999800000,10000000000):
    x=bounded(4,d)
    assert x['screen_rate_milli_floor'] is None and x['rate_withheld'] and x['post_first_commits']==3
    assert x['producer_ttft_ns_bounds']==[0,1999999]
    assert 'short_interval' in x['rate_withheld']
    if d<1000000:assert 'possible_burst' in x['rate_withheld']
x=bounded(1001,11000000000)
assert x['screen_rate_milli_floor']==90909 and not x['rate_withheld']
x=bounded(2,101*ns)
assert 'coarse_quantization' in x['rate_withheld']
assert x['screen_rate_milli_floor'] is None
y=trial(read([role,call(),args('{'),args('}'),ts,usage(401),done]))
assert y['client']['validated_action_complete_ns']==22*ns+4
assert y['client']['validated_action_complete_ns']>y['client']['channels']['validated_action']['first_ns']
assert v['client']['validated_action_complete_ns'] is None
assert v['client']['synthetic_channel_sha256'] and v['actual_prefill_ns'] is None
print('timing gates pass')
