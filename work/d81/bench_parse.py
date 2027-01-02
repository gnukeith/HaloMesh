import importlib.util, math, sys, time, resource
path, mode, V_s, ctrl = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
spec = importlib.util.spec_from_file_location("gate", path)
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
V = V_s
c = -math.log(max(1, V - 1))
# build one position raw logprobs valid near-normalized distribution
vec = [0.0] + [c] * (V - 1)
# adjust max logprob so raw sum ~1: currently sum ~2; reduce? scale by log(1/ps)
ps = math.fsum(math.exp(x) for x in vec)
delta = math.log(1.0 / ps)
vec = [x + delta for x in vec]
if max(vec) > 0:
    delta -= max(vec)
    vec = [x + delta for x in vec]
prompt = [0, 1]
completion = [0]
raw = {"complete": True, "vocab_size": V, "history_token_ids": prompt + completion,
       "positions": [{"prefix_offset": len(prompt), "logprobs": vec}]}
sampling = {"temperature": 0.7, "top_p": 1.0, "top_k": 1, "min_p": 0.0,
            "seed": 7000, "max_tokens": 1, "stop": [], "presence_penalty": 0.0, "frequency_penalty": 0.0}
if ctrl == "topk": sampling["top_k"] = 1
elif ctrl == "none": sampling["top_k"] = 0
elif ctrl == "topp": sampling["top_k"] = 0; sampling["top_p"] = 0.9
elif ctrl == "minp": sampling["top_k"] = 0; sampling["min_p"] = 0.5
work = [0]
t0 = time.perf_counter()
res = g._parse_logprobs(raw, prompt, completion, V, work, sampling)
dt = time.perf_counter() - t0
hwm = [line.strip() for line in open('/proc/self/status') if line.startswith('VmHWM')][0]
print(f"{mode} V={V} ctrl={ctrl} parse={dt:.4f}s {hwm} work={work[0]} count={res['count']}")
