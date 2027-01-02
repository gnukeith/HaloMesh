import importlib.util, math, sys, time
from array import array

path, mode, vocab_s, ctrl = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
spec = importlib.util.spec_from_file_location("gate", path)
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
V = vocab_s
c = -math.log(V - 1)
# arrays directly, like parsed logprobs storage; wide adds subnormal probability token
la = array('d', [0.0])
la.extend([c] * (V - 1))
if ctrl.startswith("wide"):
    la[-1] = -744.4400719213812
ra = array('d', (math.nextafter(x, -math.inf) if x > -100 else x for x in la))
ps_l = math.fsum(math.exp(x) for x in la)
ps_r = math.fsum(math.exp(x) for x in ra)
ls = math.log(ps_l); rs = math.log(ps_r)
sampling = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
base = ctrl.replace("wide-", "")
if base == "minp": sampling["min_p"] = 0.5
elif base == "topk": sampling["top_k"] = 10
elif base == "topp": sampling["top_p"] = 0.9
start = time.perf_counter()
if g.__file__.endswith("d63/replay_gate.py"):
    lnorm = array('d', (x - ls for x in la)); rnorm = array('d', (x - rs for x in ra))
    res = g._distribution_metrics(lnorm, 0, rnorm, 0, V, sampling, sampling)
else:
    res = g._distribution_metrics(la, 0, ra, 0, V, sampling, sampling, ls, rs)
elapsed = time.perf_counter() - start
hwm = None
for line in open('/proc/self/status'):
    if line.startswith('VmHWM:'): hwm = line.strip()
print(f"{mode} V={V} ctrl={ctrl} elapsed={elapsed:.4f}s {hwm} res={res}")
