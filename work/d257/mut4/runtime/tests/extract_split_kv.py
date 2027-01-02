"""Compile the split decisions that live inside otherwise GPU-only code."""
from pathlib import Path
import sys

src = Path(__file__).resolve().parents[1] / "src"


def between(text, first, last):
    if text.count(first) != 1:
        raise ValueError(f"expected one {first!r}")
    start = text.index(first)
    return text[start:text.index(last, start)].rstrip()


# Observe both costs, including absence of accounting on rejected requests.
# The test compares every observed decision and layout with the native planner.
header = (src / "runtime_internal.hpp").read_text()
plan = between(header, "inline SplitKvPlan split_kv_plan(", "\n}")
plan = plan.replace("split_kv_plan(", "observe(uint64_t &batch_rows, uint64_t &split_rows, ")
for cost in ("batch_rows", "split_rows"):
    plan = plan.replace("const uint64_t " + cost + " =", cost + " =")

# Keep the actual solo loop guard, graph exit, shared branch and split request.
# Elide only the work between the decisions, including non-split GPU launches.
forward = (src / "forward.cpp").read_text()
layer = between(forward, "hm_engine_status_t do_attention_layer(", "\n}")
loop = between(layer, "for (const Run &run : runs) {\n        int slot =", "uint32_t r0 = run.row0;")
start = layer.index(loop)
loop = layer[layer.rindex("\n", 0, start) + 1:start] + loop
admission = between(layer, "AttentionBatch batch{};", "\n    }") + "\n    }"
graph = between(layer, "        if (graph) {", "        if (idx_src) {")
launch = graph.index("if (hm_sparse_mla")
graph = graph[:graph.index("            if (long_attn")] + graph[graph.index("\n", launch):]
shared = between(layer, "uint32_t n_run = cr", "            uint32_t stride =")
request = between(layer, "        } else if (cnt > 1) {", "            unsigned used = 0;")

hip = (src / "runtime_ops.hip").read_text()
kernel = between(hip, "void k_attn_kv_split_build(", "\n}")
# The host fixture physically backs precisely one extra block.
kernel = kernel.replace("unsigned *err) {",
                        "unsigned *err) {\n    CHECK(blockIdx.x <= win_span + dense + overflow);")
Path(sys.argv[1]).write_text(f"""
namespace hmrt::ops {{
{plan}
}}
}}
namespace {{
hm_engine_status_t caller(const Lane &e, std::span<const Run> runs, const void *reserved,
                          bool force_multi, unsigned &planned, ops::SplitKvPlan &result,
                          int layer = 14, bool stable = false) {{
    constexpr unsigned base = 0;
    {between(layer, 'bool graph =', 'hm_context ctx =')}
    {between(layer, 'int cr =', 'bool kv_src =')}
    [[maybe_unused]] {between(layer, 'bool idx_src =', 'bool candidate_src =')}
    {admission}
    if (force_multi) multi = true;
{loop}
        (void)slot;
        {between(layer, 'uint32_t w_start = p0', 'uint8_t *ring =')}
{graph}
        {shared}
{request}
            ++planned;
            result = split;
            return HM_ENGINE_OK;
        }}
    }}
    return HM_ENGINE_OK;
}}
{kernel}
}}
}}
""")
