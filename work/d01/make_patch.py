#!/usr/bin/env python3
"""Build the D01 minimal isolated patch against reference-v8.

Reads the read-only reference, writes a private scratch copy under work/d01/patch/,
applies exact-match replacements (each asserted to apply exactly once), and emits a
unified diff. Nothing outside work/d01 is written.
"""
import os
import shutil
import subprocess
import sys

REF = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch")
A = os.path.join(OUT, "a")
B = os.path.join(OUT, "b")
FILES = ["collectives.cpp", "runtime_internal.hpp", "engine.cpp", "forward.cpp"]

# (file, old, new) -- every old string must match exactly once.
EDITS = [
    # ---------------------------------------------------------------- collectives.cpp
    ("collectives.cpp",
     "static hm_engine_status_t retire_next_slot(Engine &e);\n\n"
     "static hm_engine_status_t gather_bytes(Engine &e, const RawGather &g) {\n"
     "    if (!e.pipe) {\n"
     "        auto st = retire_next_slot(e);\n"
     "        if (st != HM_ENGINE_OK) return st;\n"
     "    }\n"
     "    auto rc = hm_rdma_allgather_bytes(",
     "static hm_engine_status_t gather_bytes(Engine &e, const RawGather &g) {\n"
     "    auto rc = hm_rdma_allgather_bytes("),

    ("collectives.cpp",
     "static void mark_retired_through(Engine &e, uint64_t gen) {\n"
     "    if (gen > e.retired_consume_gen) e.retired_consume_gen = gen;\n"
     "    if (e.retired_consume_gen >= e.consume_gen && e.consume_gen > 0) e.consuming = false;\n"
     "}\n\n",
     "// A post with no producer fence of its own on the covering stream must drain that\n"
     "// stream before the transport may reuse a slot the GPU may still be reading.\n"
     "static hm_engine_status_t fence_stream(Engine &e) {\n"
     "    return hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) == hipSuccess\n"
     "               ? HM_ENGINE_OK\n"
     "               : HM_ENGINE_E_HIP;\n"
     "}\n\n"),

    ("collectives.cpp",
     "    const uint64_t gen_before = e.consume_gen;\n"
     "    if (e.gpu_spin_sync",
     "    if (e.gpu_spin_sync"),

    ("collectives.cpp",
     "                    if (mirrored && e.device_error_mirror) *mirrored = true;\n"
     "                    mark_retired_through(e, gen_before);\n"
     "                    return true;",
     "                    if (mirrored && e.device_error_mirror) *mirrored = true;\n"
     "                    return true;"),

    ("collectives.cpp",
     "    if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess) return false;\n"
     "    mark_retired_through(e, gen_before);\n"
     "    return true;\n"
     "}\n\n"
     "bool sync_producer(Engine &e, unsigned count) {",
     "    return hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) == hipSuccess;\n"
     "}\n\n"
     "bool sync_producer(Engine &e, unsigned count) {"),

    # delete retire_all_consumed / retire_slot / retire_next_slot
    ("collectives.cpp",
     "hm_engine_status_t retire_all_consumed(Engine &e) {\n"
     "    if (!e.consuming) return HM_ENGINE_OK;\n"
     "    uint32_t latest_slot = UINT32_MAX;\n"
     "    uint64_t latest_gen = e.retired_consume_gen;\n"
     "    const unsigned slots = std::min<unsigned>(e.fabric_slots, HM_RDMA_MAX_SLOTS);\n"
     "    for (unsigned i = 0; i < slots; ++i) {\n"
     "        if (e.slot_consumed[i] && e.slot_consume_gen[i] > latest_gen) {\n"
     "            latest_gen = e.slot_consume_gen[i];\n"
     "            latest_slot = i;\n"
     "        }\n"
     "    }\n"
     "    if (latest_slot != UINT32_MAX) {\n"
     "        if (hipEventSynchronize(static_cast<hipEvent_t>(e.slot_consumed[latest_slot])) != hipSuccess)\n"
     "            return HM_ENGINE_E_HIP;\n"
     "        e.retired_consume_gen = e.consume_gen;\n"
     "    } else if (e.consumed) {\n"
     "        if (hipEventSynchronize(static_cast<hipEvent_t>(e.consumed)) != hipSuccess)\n"
     "            return HM_ENGINE_E_HIP;\n"
     "    }\n"
     "    e.consuming = false;\n"
     "    return HM_ENGINE_OK;\n"
     "}\n\n"
     "static hm_engine_status_t retire_slot(Engine &e, uint32_t slot) {\n"
     "    if (!e.consuming) return HM_ENGINE_OK;\n"
     "    if (slot < e.fabric_slots && slot < HM_RDMA_MAX_SLOTS && e.slot_consumed[slot]) {\n"
     "        const uint64_t g = e.slot_consume_gen[slot];\n"
     "        if (g > e.retired_consume_gen) {\n"
     "            if (hipEventSynchronize(static_cast<hipEvent_t>(e.slot_consumed[slot])) != hipSuccess)\n"
     "                return HM_ENGINE_E_HIP;\n"
     "            mark_retired_through(e, g);\n"
     "        }\n"
     "        return HM_ENGINE_OK;\n"
     "    }\n"
     "    return retire_all_consumed(e);\n"
     "}\n\n"
     "static hm_engine_status_t retire_next_slot(Engine &e) {\n"
     "    if (!e.consuming) return HM_ENGINE_OK;\n"
     "    return retire_slot(e, hm_rdma_engine_peek_slot(e.fabric.rdma));\n"
     "}\n\n",
     ""),

    ("collectives.cpp",
     "    auto pending = drain_reduction(e);\n"
     "    if (pending != HM_ENGINE_OK) return pending;\n"
     "    auto rst = retire_next_slot(e);\n"
     "    if (rst != HM_ENGINE_OK) return rst;\n"
     "    if (!overlap) return take_slot(e, payload, mode, c);",
     "    auto pending = drain_reduction(e);\n"
     "    if (pending != HM_ENGINE_OK) return pending;\n"
     "    // No consumer fence here. Every caller posts only after a producer fence on\n"
     "    // e.stream, and that fence drains the in-order stream, so no GPU read of the\n"
     "    // reused slot can still be in flight when the transport writes it.\n"
     "    if (!overlap) return take_slot(e, payload, mode, c);"),

    ("collectives.cpp",
     "hm_engine_status_t record_consumed(Engine &e, uint32_t slot) {\n"
     "    const uint32_t s = slot == UINT32_MAX ? e.last_acquired_slot : slot;\n"
     "    if (s < e.fabric_slots && s < HM_RDMA_MAX_SLOTS && e.slot_consumed[s]) {\n"
     "        if (hipEventRecord(static_cast<hipEvent_t>(e.slot_consumed[s]),\n"
     "                           static_cast<hipStream_t>(e.stream)) != hipSuccess)\n"
     "            return HM_ENGINE_E_HIP;\n"
     "        e.slot_consume_gen[s] = ++e.consume_gen;\n"
     "        e.consuming = true;\n"
     "        return HM_ENGINE_OK;\n"
     "    }\n"
     "    if (hipEventRecord(static_cast<hipEvent_t>(e.consumed), static_cast<hipStream_t>(e.stream)) != hipSuccess)\n"
     "        return HM_ENGINE_E_HIP;\n"
     "    e.consuming = true;\n"
     "    return HM_ENGINE_OK;\n"
     "}",
     "// The GPU read of a mapped collective result is ordered before the transport write\n"
     "// that reuses the slot by the producer fence of the reusing collective, because the\n"
     "// compute stream is in-order and every post is preceded by that fence. Recording an\n"
     "// event here would only add a system-scope acquire/release fence per collective that\n"
     "// gates nothing. Posts with no producer fence of their own call fence_stream().\n"
     "hm_engine_status_t record_consumed(Engine &, uint32_t) { return HM_ENGINE_OK; }"),

    # un-fenced post sites gain an explicit stream fence
    ("collectives.cpp",
     "    g.buffer = wire_buf;\n"
     "    if (!lane.pipe) {\n"
     "        auto st = gather_bytes(root, g);",
     "    g.buffer = wire_buf;\n"
     "    if (!lane.pipe) {\n"
     "        auto fst = fence_stream(root);\n"
     "        if (fst != HM_ENGINE_OK) return fst;\n"
     "        auto st = gather_bytes(root, g);"),

    ("collectives.cpp",
     "    g.buffer = e.gather_buf;\n"
     "    return gather_bytes(e, g);\n"
     "}",
     "    g.buffer = e.gather_buf;\n"
     "    auto fst = fence_stream(e);\n"
     "    if (fst != HM_ENGINE_OK) return fst;\n"
     "    return gather_bytes(e, g);\n"
     "}"),

    ("collectives.cpp",
     "    if (!e.pipe) {\n"
     "        auto st = retire_next_slot(e);\n"
     "        if (st != HM_ENGINE_OK) return st;\n"
     "    }\n"
     "    size_t offsets[3] = {0u, per_rank_bytes, 2u * per_rank_bytes};",
     "    if (!e.pipe) {\n"
     "        auto st = fence_stream(e);\n"
     "        if (st != HM_ENGINE_OK) return st;\n"
     "    }\n"
     "    size_t offsets[3] = {0u, per_rank_bytes, 2u * per_rank_bytes};"),

    ("collectives.cpp",
     "    if (!e.pipe) {\n"
     "        auto st = retire_next_slot(e);\n"
     "        if (st != HM_ENGINE_OK) return st;\n"
     "    }\n"
     "    const uint32_t bytes = n_words*sizeof(uint32_t);",
     "    if (!e.pipe) {\n"
     "        auto st = fence_stream(e);\n"
     "        if (st != HM_ENGINE_OK) return st;\n"
     "    }\n"
     "    const uint32_t bytes = n_words*sizeof(uint32_t);"),

    ("collectives.cpp",
     "        if (hipStreamSynchronize(stream) != hipSuccess) return HM_ENGINE_E_HIP;\n"
     "        mark_retired_through(e, e.consume_gen);\n",
     "        if (hipStreamSynchronize(stream) != hipSuccess) return HM_ENGINE_E_HIP;\n"),

    # ---------------------------------------------------------- runtime_internal.hpp
    ("runtime_internal.hpp",
     "    void *consumed = nullptr, *produced = nullptr;\n"
     "    void *slot_consumed[HM_RDMA_MAX_SLOTS]{};\n"
     "    uint64_t slot_consume_gen[HM_RDMA_MAX_SLOTS]{};\n"
     "    uint64_t consume_gen = 0, retired_consume_gen = 0;\n"
     "    uint32_t last_acquired_slot = UINT32_MAX;\n"
     "    bool consuming = false;\n",
     "    void *produced = nullptr;\n"
     "    uint32_t last_acquired_slot = UINT32_MAX;\n"),

    ("runtime_internal.hpp",
     "hm_engine_status_t record_consumed(Engine &e, uint32_t slot = UINT32_MAX);\n"
     "hm_engine_status_t retire_all_consumed(Engine &e);\n",
     "hm_engine_status_t record_consumed(Engine &e, uint32_t slot = UINT32_MAX);\n"),

    # ------------------------------------------------------------------- engine.cpp
    ("engine.cpp",
     "    if (e.produced) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.produced)));\n"
     "    if (e.consumed) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.consumed)));\n"
     "    e.produced = e.consumed = nullptr;\n"
     "    for (unsigned i = 0; i < HM_RDMA_MAX_SLOTS; ++i) {\n"
     "        if (e.slot_consumed[i]) {\n"
     "            report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.slot_consumed[i])));\n"
     "            e.slot_consumed[i] = nullptr;\n"
     "        }\n"
     "        e.slot_consume_gen[i] = 0;\n"
     "    }\n"
     "    e.consume_gen = e.retired_consume_gen = 0;\n"
     "    e.last_acquired_slot = UINT32_MAX;\n"
     "    e.consuming = false;\n",
     "    if (e.produced) report_cleanup(hipEventDestroy(static_cast<hipEvent_t>(e.produced)));\n"
     "    e.produced = nullptr;\n"
     "    e.last_acquired_slot = UINT32_MAX;\n"),

    ("engine.cpp",
     "    e.fabric_slots = rc.slots;\n"
     "    for (unsigned i = 0; i < rc.slots; ++i) {\n"
     "        if (!e.slot_consumed[i]) {\n"
     "            hipEvent_t ev = nullptr;\n"
     "            if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess)\n"
     "                return HM_ENGINE_E_HIP;\n"
     "            e.slot_consumed[i] = ev;\n"
     "        }\n"
     "        e.slot_consume_gen[i] = 0;\n"
     "    }\n"
     "    e.consume_gen = e.retired_consume_gen = 0;\n"
     "    e.last_acquired_slot = UINT32_MAX;\n",
     "    e.fabric_slots = rc.slots;\n"
     "    e.last_acquired_slot = UINT32_MAX;\n"),

    ("engine.cpp",
     "    hipEvent_t event;\n"
     "    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return HM_ENGINE_E_HIP;\n"
     "    e.consumed = event;\n"
     "    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return HM_ENGINE_E_HIP;\n"
     "    e.produced = event;\n",
     "    hipEvent_t event;\n"
     "    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return HM_ENGINE_E_HIP;\n"
     "    e.produced = event;\n"),

    # ------------------------------------------------------------------ forward.cpp
    ("forward.cpp",
     "    // Retire any mapped collective results once, before either lane acquires.\n"
     "    if (auto rst = retire_all_consumed(e); rst != HM_ENGINE_OK) return rst;\n",
     "    // Two lanes post from different streams, so no single producer fence covers the\n"
     "    // other lane's reads. Drain both before either lane acquires.\n"
     "    if (hipStreamSynchronize(a_stream) != hipSuccess ||\n"
     "        hipStreamSynchronize(b_stream) != hipSuccess) return HM_ENGINE_E_HIP;\n"),
]


def main() -> int:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for d in (A, B):
        os.makedirs(d)
    for f in FILES:
        shutil.copyfile(os.path.join(REF, f), os.path.join(A, f))
        shutil.copyfile(os.path.join(REF, f), os.path.join(B, f))

    text = {f: open(os.path.join(B, f)).read() for f in FILES}
    counts = {}
    for f, old, new in EDITS:
        n = text[f].count(old)
        if n != 1:
            print(f"FAIL {f}: expected 1 match, got {n} for:\n{old[:200]}", file=sys.stderr)
            return 1
        text[f] = text[f].replace(old, new, 1)
        counts[f] = counts.get(f, 0) + 1
    for f in FILES:
        open(os.path.join(B, f), "w").write(text[f])

    patch = []
    for f in FILES:
        r = subprocess.run(["diff", "-u", f"a/{f}", f"b/{f}"],
                           cwd=OUT, capture_output=True, text=True)
        patch.append(r.stdout)
    body = "".join(patch)
    with open(os.path.join(OUT, "d01_drop_consumer_fence.patch"), "w") as fh:
        fh.write(body)
    for f in FILES:
        print(f"{f}: {counts.get(f, 0)} edits")
    print(f"patch bytes: {len(body)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())