"""Strict b8 fresh-process text measurement. No I/O, raw response retention, or token-ID claims."""
import hashlib, json, math, runpy
from pathlib import Path
assert __debug__
base=Path(__file__).resolve().parents[2]
reduce_path=base/'lab/solo-200/reduce.py'
assert not reduce_path.is_symlink() and hashlib.sha256(reduce_path.read_bytes()).hexdigest()=='7acd20b9f50e3468ef71d85fa5f9dc0c5262365265029f6f2922c05d5fe415f0'
red=runpy.run_path(str(reduce_path))
metrics=red['parse_prometheus']
model='deepseek-v4.1-flash-1214'
def require(ok):
    if not ok:raise ValueError('sample outside protocol')
def strict(text):
    def pair(pairs):
        r=dict(pairs);require(len(r)==len(pairs));return r
    def bad(_):raise ValueError('nonfinite')
    def finite(value):
        x=float(value);require(math.isfinite(x));return x
    return json.loads(text,object_pairs_hook=pair,parse_constant=bad,parse_float=finite)
def num(x,minimum=0):
    require(type(x)==int and minimum<=x<1<<63)
    return x
def qstats(gaps):
    if not gaps:return dict(n=0,longest_ns=None)
    ordered=sorted(gaps)
    out=dict(n=len(gaps),longest_ns=max(gaps))
    for pct in (50,95,99):
        if len(gaps)*(100-pct)>=100:out['p%d_ns'%pct]=ordered[(len(gaps)*pct+99)//100-1]
    return out
class Stream:
    def __init__(self,start):
        self.start=num(start);self.last=start;self.headers=None;self.done=None;self.end=None
        self.action_complete=None;self.role=False;self.finish=None;self.usage=None;self.response=None;self.keepalives=0
        self.events=[];self.digests={};self.tools=[];self.size=0
    def stamp(self,t):
        require(num(t)>=self.last);self.last=t;return t-self.start
    def opened(self,t):
        require(self.headers is None)
        self.headers=self.stamp(t)
    def emit(self,what,more,at):
        require(type(more)==str)
        if more:
            self.digests.setdefault(what,hashlib.sha256()).update(more.encode('utf-8'))
            self.events.append([what,at])
    def frame(self,raw,t):
        at=self.stamp(t)
        self.size+=len(raw)
        require(self.headers is not None and self.done is None and self.size<=64*2**20 and len(self.events)<65536)
        if raw==b': keepalive':
            require(self.role and self.finish is None);self.keepalives+=1;return
        if raw==b'data: [DONE]':
            require(self.usage is not None);self.done=at;return
        require(raw.startswith(b'data: ') and len(raw)<2**20)
        v=strict(raw[6:].decode('utf8'))
        require(type(v)==dict and set(v)=={'model','created','object','id','usage','choices'})
        require(v['model']==model and v['object']=='chat.completion.chunk')
        rid=(v['id'],v['created']);require(type(rid[0])==str and 1<=len(rid[0])<=192);num(rid[1])
        if self.response is None:self.response=rid
        require(self.response==rid)
        choices=v['choices'];require(type(choices)==list)
        if choices==[]:
            require(self.finish and self.usage is None)
            u=v['usage'];i=num(u['prompt_tokens'],1);n=num(u['completion_tokens'],1)
            require(num(u['total_tokens'])==i+n)
            c=num(u['prompt_tokens_details']['cached_tokens'])
            r=num(u['completion_tokens_details']['reasoning_tokens'])
            require(c<=i and r<=n)
            self.usage=(i,n,c,r);return
        require(len(choices)==1 and self.finish is None and v['usage'] is None)
        row=choices[0];require(type(row)==dict and set(row)=={'index','delta','finish_reason'} and num(row['index'])==0)
        delta=row['delta'];reason=row['finish_reason']
        require(type(delta)==dict)
        if not self.role:
            require(delta=={'role':'assistant','content':''} and reason is None)
            self.role=True;return
        if reason is not None:
            require(not delta and reason in ('length','stop','tool_calls'))
            require((reason=='tool_calls')==bool(self.tools))
            for args in self.tools:require(isinstance(strict(''.join(args)),dict))
            if self.tools and self.action_complete is None:self.action_complete=at
            self.tools.clear();self.finish=reason;return
        require(type(delta)==dict and len(delta)==1)
        if 'tool_calls' in delta:
            calls=delta['tool_calls'];require(type(calls)==list and len(calls)==1)
            item=calls[0];index=num(item['index']);f=item['function'];args=f['arguments']
            if 'name' in f:
                require(set(item)=={'index','function','type','id'} and set(f)=={'name','arguments'})
                require(index==len(self.tools)<64 and item['type']=='function' and args=='')
                require(f['name']=='read_dataset' and type(item['id'])==str and 0<len(item['id'])<256)
                if self.tools and self.action_complete is None:self.action_complete=at
                self.tools.append([])
                self.emit('validated_action',str(index)+'/'+f['name']+'/',at)
            else:
                require(set(item)=={'index','function'} and set(f)=={'arguments'})
                require(index==len(self.tools)-1 and type(args)==str)
                self.tools[index].append(args);self.emit('validated_arguments',args,at)
        elif 'content' in delta:self.emit('visible',delta['content'],at)
        else:self.emit('reasoning',delta['reasoning_content'],at)
    def close(self,t):
        require(self.done is not None and self.end is None)
        self.end=self.stamp(t)
    def report(self):
        require(self.end is not None and self.usage is not None)
        timings={}
        for ch in ['visible','reasoning','validated_action','validated_arguments']:
            stamp=[t for label,t in self.events if label==ch]
            if stamp:timings[ch]=dict(first_ns=stamp[0],last_ns=stamp[-1],events=len(stamp),
                gaps=qstats([b-a for a,b in zip(stamp,stamp[1:])]))
        require('visible' in timings or 'validated_action' in timings)
        return dict(headers_ns=self.headers,done_ns=self.done,eof_ns=self.end,keepalives=self.keepalives,
            finish=self.finish,channels=timings,deliveries=self.events,
            validated_action_complete_ns=self.action_complete,
            synthetic_channel_sha256={k:h.hexdigest() for k,h in self.digests.items()})
def single(before,after,stream,uid,positions=131072,reserve=8192):
    i,n,c,reasoning=stream.usage
    require(i==positions and 1<n<=reserve and c==0)
    if stream.finish=='length':require(n==reserve)
    require(before['int']['halomesh_requests_total']==before['int']['halomesh_prefix_lookups_total']==0)
    require(not before['per_user'] and not before['per_model'])
    labels=dict(input_tokens=i,output_tokens=n,requests=1)
    require(after['per_user']=={uid:labels} and after['per_model']=={model:labels})
    for name,val in {**labels,'prefix_cache_hits':0,'armor_opt_outs':0,'prefix_lookups':1}.items():
        field='halomesh_'+name+'_total'
        require(after['int'][field]==val and before['int'][field]==0)
    def exact(section,name):
        fields=['halomesh_'+name+'_'+x for x in ['min','avg','max']]
        require(all(before[section][k]==0 for k in fields))
        vals={after[section][k] for k in fields};require(len(vals)==1)
        return num(vals.pop(),1)
    q=exact('milli','decode_tokens_per_second');overall=exact('milli','tokens_per_second')
    tt=exact('int','ttft_ms')
    span=lambda a,x:[a//(x+1)+1,a//x]
    dec=span((n-1)*10**12,q)
    whole=span(n*10**6,overall)
    client=stream.report()
    earliest=min(r['first_ns'] for r in client['channels'].values())
    # Prometheus values use as_millis().max(1). For 1 the lower bound is zero.
    lower=lambda x:0 if x==1 else x*10**6
    upper=lambda x:(x+1)*10**6-1
    first=[lower(tt),upper(tt)]
    elapsed=[lower(whole[0]),upper(whole[1])]
    require(dec[0]<=dec[1] and whole[0]<=whole[1] and first[0]<=earliest)
    require(first[0]+dec[0]<=min(stream.done,elapsed[1]) and elapsed[0]<=stream.end)
    withheld=[]
    if dec[0]<10**10:withheld.append('short_interval')
    if dec[0]<10**6:withheld.append('possible_burst')
    if (dec[1]-dec[0])*10000>500*dec[0]:withheld.append('coarse_quantization')
    # Keep raw evidence. Only the screen field may be reported as a diagnostic rate.

    return dict(input=i,restored=0,new_input=i,output=n,reported_reasoning=reasoning,producer_ttft_ms_floor=tt,
        post_first_commits=n-1,post_first_millitokens_s_floor=q,decode_ns_bounds=dec,total_producer_ms_bounds=whole,
        producer_ttft_ns_bounds=first,total_producer_ns_bounds=elapsed,
        screen_rate_milli_floor=None if withheld else q,rate_withheld=withheld,
        client=client,exact_token_parity=None,actual_prefill_ns=None,rolling_floor=None,qualifies=False)
