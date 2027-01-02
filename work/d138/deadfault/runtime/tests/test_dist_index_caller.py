"""Compile only the host index path, including its solo attention call site."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile


def section(source, start, stop):
    if source.count(start) != 1:
        raise ValueError(f"expected one caller anchor {start!r}")
    i = source.index(start)
    return source[i:source.index(stop, i)]


def caller(root):
    src = root / "runtime/src"
    forward = (src / "forward.cpp").read_text()
    engine = (src / "engine.cpp").read_text()
    index = (root / "hip/index.hip").read_text()
    solo = section(forward, "    if (!multi) for (const Run &run : runs) {", "        if (int stage_i = ext_draft_pick_stage")
    shared = "hm_index_iu8_shared_with_maxima(" in (root / "include/halomesh_kernels.h").read_text()
    return "\n".join([
        f"constexpr bool shared_entry = {str(shared).lower()};",
        "namespace hm {",
        section(index, "unsigned tile_count(unsigned width) {", "hm_status_t select_pass("),
        "}",
        "using hm::row_words;",
        section(index, "size_t hm_select_scratch_bytes(", "\n}"), "}",
        "namespace hmrt {",
        section(engine, "bool runtime_options(Engine &e) {", "\n}"), "}",
        section(forward, "static inline hm_context ctx_of(", "static inline uint16_t *bf_ptr"),
        section(forward, "static int source_enum(", "static hm_engine_status_t ensure_pages"),
        section(forward, "static hm_engine_status_t index_queries_chunk(", "// Finish every source page"),
        """YocoPlan cold_plan(Engine &e, std::span<const Run> runs) {
            const auto &plan = e.plan;""",
        section(forward, "    auto &first_seq = *e.slot_seq[runs.front().seqslot];",
                "    st = target_layers("),
        "    return yoco;", "}",
        section(forward, "hm_engine_status_t do_attention_layer(", "    hm_context ctx = ctx_of(e);"),
        """    (void)L; (void)x_norm; (void)direct;
    if (long_attn || second != bool(base)) return HM_ENGINE_E_PROTOCOL;
    hm_engine_status_t st = HM_ENGINE_OK;""",
        section(forward, "    bool multi = !graph && !base", "\n"),
        section(forward, "    int cr = compress_ratio(layer);", "\n"),
        section(forward, "    bool idx_src = is_index_source(layer);", "\n"),
        section(forward, "        ops::fill_index_lengths(", "\n"),
        section(solo, "    if (!multi) for (const Run &run : runs) {", "        SeqState *seq"),
        section(solo, "        if (idx_src) {\n            const auto &plan", "\n        }"), "}",
        "    }", "    return st;", "}",
        section(forward, "struct TargetBatch {", "\n};"), "};",
        """hm_engine_status_t solo_index(Engine &e, int layer, TargetBatch &batch, const YocoPlan &yoco) {
    const bool ffn = false, long_graph = false;
    ModelWeights::LayerW L{};
    const uint16_t *x = nullptr;
    const uint16_t **direct = nullptr;
    OutputReduction *reserved = nullptr;""",
        section(forward, "    const auto spans = yoco.spans(layer,batch.start,batch.count);",
                "        auto *cur = batch.cur"),
        section(forward, "            const bool long_attn = long_graph", "            return ffn ?"),
        "        return " + section(forward, "do_attention_layer(e,L,layer,n,x,runs,base,", "\n        };"),
        "    }", "    return HM_ENGINE_E_PROTOCOL;", "}", "}",
    ])


if __name__ == "__main__":
    test = Path(__file__).resolve()
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else test.parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        (build / "index_caller.inc").write_text(caller(root))
        exe = build / "caller"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-DNDEBUG",
                        "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off",
                        "-DHM_TIER1_EAGER_FUSIONS=0", "-I", build, "-I", root / "runtime/src",
                        "-I", root / "include", "-I", root / "runtime/include",
                        "-I", root / "transport/include", "-I", root / "hip",
                        test.with_suffix(".cpp"), "-o", exe], check=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("HALOMESH_")}
        subprocess.run([exe], env=env, check=True)
