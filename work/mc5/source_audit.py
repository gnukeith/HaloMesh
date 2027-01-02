#!/usr/bin/env python3
"""Static audit of the candidate against the untouched base."""
import pathlib, re, sys

root = pathlib.Path(__file__).resolve().parent
base, cand = root / "base", root / "candidate"
fails, notes = [], []

def text(tree, rel):
    return (tree / rel).read_text()

def need(cond, what):
    (notes if cond else fails).append(("ok  " if cond else "FAIL") + " " + what)

# 1. No new environment knob and no new engine flag.
def env_names(tree):
    return sorted(re.findall(r'"(HALOMESH_[A-Z0-9_]+)"', text(tree, "runtime/src/engine.cpp")))
need(env_names(base) == env_names(cand), "environment knob set unchanged (%d names)" % len(env_names(cand)))

# 2. The two-base helper is the only way the MLA kernels reach the cache.
for rel in ("hip/attention.hip", "hip/attention_prefill.hpp"):
    t = text(cand, rel)
    need(t.count("attention_row(") >= 1, rel + " calls attention_row")
    need("cache + size_t(k) * 512" not in t, rel + " has no direct cache row address")
    need("cache + size_t(k)*512" not in t, rel + " has no direct cache row address (spaced)")

# 3. hm_sparse_mla validates the new fields.
t = text(cand, "hip/attention.hip")
need("p.kv_hi && (!p.kv || !aligned(p.kv_hi, 2) || p.kv_split > p.n)" in t,
     "hm_sparse_mla rejects a split bank without a base or with a split past n")

# 4. The tail map offset is one row stride, not two.
t = text(cand, "runtime/src/forward.cpp")
need("e.tmp_bf16 + size_t(split.overflow) * kHeadDim);" in t,
     "tail map starts one row stride after the tail rows")
need("* kHeadDim * 2)" not in t.split("split.overflow")[1][:200], "no doubled tail map stride")

# 5. The original private path is retained and the gate is explicit.
need("} else for (uint32_t off = 0; off < cnt;) {" in t, "original LongKvBatch loop retained")
need("ops::attention_kv_build_batch(" in t, "original batch build still called")
need("const SplitKv split = cr == 2 && !defer_window_shared" in t,
     "gate is ratio two with a live window_tmp")

# 6. No new synchronisation, copy or allocation on the path.
for rel in ("runtime/src/forward.cpp", "runtime/src/runtime_ops.hip"):
    b, c = text(base, rel), text(cand, rel)
    for token in ("hipDeviceSynchronize", "hipStreamSynchronize", "hipMemcpy", "hipMalloc"):
        need(c.count(token) == b.count(token), rel + " adds no " + token)

# 7. Exactly two new kernels and two new host wrappers.
b, c = text(base, "runtime/src/runtime_ops.hip"), text(cand, "runtime/src/runtime_ops.hip")
need(c.count("__global__ void") - b.count("__global__ void") == 2, "two new kernels")
need("void attention_kv_build_split(" in c and "void split_kv_indices(" in c,
     "two new host wrappers")

# 8. The layout refuses a tail that cannot fit the index scratch alias.
t = text(cand, "runtime/src/runtime_internal.hpp")
need("> kTmpBf16Bytes) return {};" in t, "layout refuses a tail larger than tmp_bf16")
need("inline int32_t split_kv_index(" in t, "split_kv_index present")

# 9. No new file, no new include.
added = {p.relative_to(cand) for p in cand.rglob("*") if p.is_file()} - \
        {p.relative_to(base) for p in base.rglob("*") if p.is_file()}
need(not added, "no new source file (%s)" % (sorted(map(str, added)) or "none"))
b, c = text(base, "runtime/src/runtime_ops.hip"), text(cand, "runtime/src/runtime_ops.hip")
need(c.count("#include") == b.count("#include"), "no new include in runtime_ops.hip")

for line in notes + fails:
    print(line)
print("audit_checks=%d audit_failures=%d" % (len(notes) + len(fails), len(fails)))
sys.exit(1 if fails else 0)
