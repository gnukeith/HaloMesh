import collections,json,subprocess,pathlib,sys
data=collections.defaultdict(list)
gate=pathlib.Path.home()/'.local/share/halomesh/checks/engine-perf-integrity/scripts/perf_gate.py'
for line in open(sys.argv[1]):
    bs,k,d,p,n,a,b=line.split()
    data[(bs,k,d,p)].append((float(a),float(b)))
assert len(data)==12
for key,runs in data.items():
    assert len(runs) in (16,48,128)
    for i,f in enumerate(['a.jsonl','b.jsonl']):
        with open(f,'w') as out:
            for t in runs:
                print(json.dumps(dict(correct=True,batch=key[0],width=key[1],depth=key[2],pattern=key[3],threads=1,us=t[i])),file=out)
    result=subprocess.run(['python3',str(gate),'a.jsonl','b.jsonl','--metric','us:lower','--match-keys','batch,width,depth,pattern,threads'],capture_output=True,text=True)
    assert result.returncode in [0,1,3],result.stderr
    print(*key,'gate',result.returncode,*[v.strip() for v in result.stdout.splitlines() if 'median ' in v and 'CI ' in v])
for p in ['a.jsonl','b.jsonl']: pathlib.Path(p).unlink()
