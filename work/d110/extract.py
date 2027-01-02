#!/usr/bin/env python3
"""Extract exact source snippets from a fully patched d106 tree for d110 tests."""
from pathlib import Path
import hashlib
import re
import sys

root = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

collectives = (root / "runtime/src/collectives.cpp").read_text()
internal = (root / "runtime/src/runtime_internal.hpp").read_text()
math = (root / "runtime/src/math.cpp").read_text()
tests = (root / "runtime/tests/test_runtime.cpp").read_text()
spec = (root / "runtime/src/spec.cpp").read_text()
forward = (root / "runtime/src/forward.cpp").read_text()


def slice_between(text, start, end):
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j].rstrip() + "\n"


def require_once(text, needle):
    assert text.count(needle) == 1, (needle, text.count(needle))


# Production binary32 floor, select_sharded_owner and combine_sharded_softmax_stats.
prod = slice_between(collectives,
                     "bool combine_sharded_softmax_stats(",
                     "hm_engine_status_t exchange_softmax_stats(")
require_once(prod, "bool sample_target_f32_floor(double target, float &out) {")
require_once(prod, "hm_engine_status_t select_sharded_owner(")
assert "if (double(f) > target) f = std::nextafterf(f, 0.0f);" in prod
(out / "prod.inc").write_text("// extracted from patched runtime/src/collectives.cpp\n" + prod)

# ShardedSoftmaxGlobal and kVocab.
struct = slice_between(internal, "struct ShardedSoftmaxGlobal {", "bool combine_sharded_softmax_stats(")
struct = struct[:struct.index("\n};") + 3] + "\n"
assert struct.count("struct ShardedSoftmaxGlobal") == 1
(out / "struct.inc").write_text("// extracted from patched runtime/src/runtime_internal.hpp\n" + struct)
kv_line = next(line for line in internal.splitlines() if line.strip().startswith("constexpr int kVocab ="))
(out / "kv.inc").write_text(kv_line + "\n")

# split32_extents helper.
math_inc = slice_between(math, "void split32_extents(int dim, int out[3]) {",
                         "int split32_offset(int dim, int rank) {")
math_inc = math_inc[:math_inc.index("\n}\n") + 2] + "\n"
assert math_inc.count("void split32_extents") == 1
(out / "math.inc").write_text("// extracted from patched runtime/src/math.cpp\n" + math_inc)

# Existing host simulation lambdas from test_sharded_gpu_spec_sampling section 3.
sim = slice_between(tests, "auto sim_softmax_stats =", "std::vector<float> q_full(kVocab)")
for name in ("sim_softmax_stats", "sim_sample_shard", "sim_residual_sum", "sim_sample_residual"):
    assert sim.count(f"auto {name} =") == 1, name
(out / "sim.inc").write_text("// extracted from patched runtime/tests/test_runtime.cpp\n" + sim)

# New permanent section 6.
marker = "/* 6. Binary32 floor, sharded owner validation, and known accumulation witnesses. */"
i = tests.index(marker)
j = tests.index("\n}\n\nstatic void test_dspine2_runtime_and_lossless", i)
block = tests[i:j].rstrip() + "\n"
assert block.count(marker) == 1
assert block.rstrip().endswith("}")
(out / "tests.inc").write_text("// extracted from patched runtime/tests/test_runtime.cpp\n" + block)

# All four existing callers must check HM_ENGINE_OK.
existing = tests[:tests.index(marker)]
flat_existing = re.sub(r"\s+", " ", existing)
expected_checks = [
    "CHECK(select_sharded_owner(gq.w, gq.local_sum, u, owner, ltarget) == HM_ENGINE_OK)",
    "CHECK(select_sharded_owner(gp.w, gp.local_sum, u_edge, owner, ltarget) == HM_ENGINE_OK)",
    "CHECK(select_sharded_owner(rw, res_sh, u, owner, ltarget) == HM_ENGINE_OK)",
    "CHECK(select_sharded_owner(w_force, ls, 0.5, owner, ltarget) == HM_ENGINE_OK)",
]
assert flat_existing.count("select_sharded_owner(") == 4
for needle in expected_checks:
    assert needle in flat_existing, needle

# Production callers propagate select_sharded_owner errors.
flat_spec = re.sub(r"\s+", " ", spec)
flat_forward = re.sub(r"\s+", " ", forward)
assert flat_spec.count("select_sharded_owner(") == 1
assert flat_forward.count("select_sharded_owner(") == 2
assert ("st = select_sharded_owner(globals[k].w, globals[k].local_sum, rng.uniform01(), "
        "owners[k], local_target); if (st != HM_ENGINE_OK) return st;") in flat_spec
assert ("hm_engine_status_t st = select_sharded_owner(ps.w, ps.local_sum, "
        "vrng.uniform01(), owner, local_target); if (st != HM_ENGINE_OK) return st;") in flat_forward
assert ("st = select_sharded_owner(w, r_sums[i], res_tasks[r0 + i].u_res, owner, "
        "local_target); if (st != HM_ENGINE_OK) return st;") in flat_forward

for label, path in [
    ("collectives.cpp", root / "runtime/src/collectives.cpp"),
    ("runtime_internal.hpp", root / "runtime/src/runtime_internal.hpp"),
    ("math.cpp", root / "runtime/src/math.cpp"),
    ("test_runtime.cpp", root / "runtime/tests/test_runtime.cpp"),
    ("spec.cpp", root / "runtime/src/spec.cpp"),
    ("forward.cpp", root / "runtime/src/forward.cpp"),
]:
    print(label, hashlib.sha256(path.read_bytes()).hexdigest())
for name in ("prod.inc", "struct.inc", "kv.inc", "math.inc", "sim.inc", "tests.inc"):
    print(name, hashlib.sha256((out / name).read_bytes()).hexdigest())
print("four existing caller status checks: OK; production error propagation lines: OK")
