#!/usr/bin/env python3
# Apply minimal Y20 delta: plumb max_depth + blockwise skip in fast helper and generic loop.
import difflib, hashlib
from pathlib import Path
PIN = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y20/candidate")
s = (PIN / "runtime/src/dspine2.cpp").read_text()
o = s
# 1. allgather signature + validation + merge call
s = s.replace(
"""                                          bool ordered = true, bool already_synced = false) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;""",
"""                                          bool ordered = true, bool already_synced = false,
                                          uint32_t max_depth = uint32_t(kDspine2Block)) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
    if (!max_depth || max_depth > uint32_t(kDspine2Block)) return HM_ENGINE_E_INVALID;""", 1)
assert s != o; o = s
s = s.replace(
"""    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered);
    return HM_ENGINE_OK;""",
"""    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered, max_depth);
    return HM_ENGINE_OK;""", 1)
assert s != o; o = s
# 2. fast helper signature/depth + block loop
s = s.replace(
"""static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
    constexpr size_t cap = kDspine2Pass1TopK;""",
"""static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start,
                                                  uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    constexpr size_t cap = kDspine2Pass1TopK;""", 1)
assert s != o; o = s
# Locate fast helper loop (unique: first "for (uint32_t r = start; r < rows; ++r) {")
old = "    for (uint32_t r = start; r < rows; ++r) {"
new = """    for (uint32_t r0 = start - start % block; r0 < rows; r0 += block) {
        const uint32_t r_begin = std::max(r0, start);
        const uint32_t r_stop = r0 + std::min<uint32_t>(depth, rows - r0);
        for (uint32_t r = r_begin; r < r_stop; ++r) {"""
assert s.count(old) == 1
s = s.replace(old, new, 1)
old = """        }
    }
    return rows;
}

void dspine2_merge_topk"""
new = """        }
        }
    }
    return rows;
}

void dspine2_merge_topk"""
assert s.count(old) == 1
s = s.replace(old, new, 1)
# 3. merge signature + next_row + merge_run + generic loop
old = """                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };"""
new = """                        bool ordered, uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    if (depth == 0u) return;
    auto next_row = [&](uint32_t r) -> uint32_t {
        if (r >= rows) return rows;
        const uint32_t r0 = r - r % block;
        const uint32_t stop = r0 + std::min<uint32_t>(depth, rows - r0);
        if (r < stop) return r;
        const uint32_t nr = r0 + block;
        return nr < rows ? nr : rows;
    };
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start, max_depth);
    };"""
assert s.count(old) == 1
s = s.replace(old, new, 1)
old = "    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {"
new = "    for (uint32_t r = first; r < rows; r = merge_run(next_row(r + 1))) {"
assert s.count(old) == 1
s = s.replace(old, new, 1)
# 4. caller passes max_count
old = """    // Pass-1 consumers (prefix length stopping, candidate packing, and slot-0 selection
    // with Rank-0 agreement) do not require global sorted output; keep exact winner-set
    // and (val desc, id asc) boundary tie-breaking inside dspine2_merge_topk(..., false).
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true);"""
new = """    // Pass-1 consumers (prefix length stopping, candidate packing, and slot-0 selection
    // with Rank-0 agreement) do not require global sorted output; keep exact winner-set
    // and (val desc, id asc) boundary tie-breaking inside dspine2_merge_topk(..., false).
    // Rows at depth >= max_count are received on the unchanged wire but never read: skip.
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true,
                                max_count);"""
assert s.count(old) == 1
s = s.replace(old, new, 1)
Path("cand_dspine2.cpp").write_text(s)
# header
h = (PIN / "runtime/src/runtime_internal.hpp").read_text(); ho = h
h = h.replace(
"""void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered = true);""",
"""void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered = true, uint32_t max_depth = uint32_t(kDspine2Block));""", 1)
assert h != ho
Path("cand_runtime_internal.hpp").write_text(h)
def mkdiff(name, a, b):
    return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True),
        fromfile=f"a/{name}", tofile=f"b/{name}", n=3))
patch = mkdiff("runtime/src/dspine2.cpp", (PIN/"runtime/src/dspine2.cpp").read_text(), s) + \
        mkdiff("runtime/src/runtime_internal.hpp", (PIN/"runtime/src/runtime_internal.hpp").read_text(), h)
Path("y20-skip.diff").write_text(patch)
print("cand_dspine2", hashlib.sha256(s.encode()).hexdigest())
print("cand_header", hashlib.sha256(h.encode()).hexdigest())
print("diff bytes", len(patch))
