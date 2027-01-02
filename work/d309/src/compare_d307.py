import json,pathlib,os
allowed={'burst_full72_equal':['n2'],'burst_full72_cost':['n2'],'window_cold_165':['n2'],'window_cached_120':['n2'],'window_cost':['n1','n2'],'d307_total':['n1','n2']}
def read(d):
 rows=[json.loads(i) for i in (d/'out'/'d307_results.jsonl').read_text().splitlines()]
 assert len(rows)==len({i['case'] for i in rows})==29
 for i in rows:
  for k in allowed.get(i['case'],[]):assert i.pop(k)>0
 return rows
a=read(pathlib.Path(os.environ['D307']))
b=read(pathlib.Path('.'))
assert a==b
print('29/29 ordinal and non-timing fields agree. Excluded only',allowed)
for row in b[12:]:print(*row.values())
