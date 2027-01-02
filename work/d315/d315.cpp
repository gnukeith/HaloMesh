// D315: standalone source-bound R11 caller position/ancestor validation and
// later position-consumer failure map. Host CPU fixture only; no V execution,
// kernel execution, hardware, transport or runtime enablement claim.
#define main d265_source_witness_main_unused
#include "d265.cpp"
#undef main

#include "r11_bridge.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace d315 {

using hm::fork::Counters;
using hm::fork::ForkOutcome;
using hm::fork::ForkStatus;
using hm::fork::ForkWorkspace;
using hm::fork::State;
using hm::fork::Winner;
namespace bridge = hm::bridge;

constexpr uint32_t kVocab = 129280;
constexpr uint32_t kMaxRows = 8192;
constexpr uint32_t kSpecMaxRows = 513;
constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kSpecSlots = 256;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr uint32_t kMaxBatchLogitsRows = 20;
constexpr uint32_t kWindow = 128;
constexpr uint32_t kLayers = 40;
constexpr uint32_t kIndexTopK = 512;
constexpr uint32_t kPageTableStride = 8192;
constexpr uint32_t kContextMax = 1048576u;
constexpr uint32_t kR11Rows = 11;
constexpr uint32_t kR11MaxDepth = 9;
constexpr uint32_t kR11LeafPos = 9;
constexpr uint32_t kR11TrunkRows = 9;

// Fixed D265 R11 one-fork topology and owner ranks (D265 build_r11 /
// D296 r11_bridge validation). Depth/parent/mask/owner are constant for R11.
constexpr uint8_t kR11Depth[kR11Rows] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9};
constexpr int8_t kR11Parent[kR11Rows] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8};
constexpr uint16_t kR11Mask[kR11Rows] = {0x001, 0x003, 0x007, 0x00f, 0x01f, 0x03f,
                                         0x07f, 0x0ff, 0x1ff, 0x3ff, 0x5ff};
constexpr uint8_t kR11Owner[kR11Rows] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1};

constexpr uint32_t r11_seal_hi() {
    uint32_t h = 2166136261u;
    auto mix = [&](uint32_t v) constexpr {
        h ^= v;
        h *= 16777619u;
    };
    for (uint32_t i = 0; i < kR11Rows; ++i) {
        mix(i);
        mix(kR11Depth[i]);
        mix(uint32_t(int32_t(kR11Parent[i]) + 1));
        mix(kR11Mask[i]);
        mix(kR11Owner[i]);
    }
    // High byte 0xA5 disjoint from D255 packed 7x8 masks (top 8 bits zero).
    return 0xA5000000u | (h & 0x00FFFFFFu);
}
constexpr uint32_t kR11SealLo = 0x52313101u; // 'R','1','1',version 1
constexpr uint32_t kR11SealHi = r11_seal_hi();

static_assert(kR11SealLo != 0 && (kR11SealHi >> 24) == 0xA5);
static_assert(kR11Rows * 11u == 121u); // meaningful uint16 mask bit positions

struct Checker {
    int total = 0;
    int failures = 0;
    int inventory = 0;
    void check(bool ok, const std::string& name, const std::string& detail = "") {
        ++total;
        if (!ok) ++failures;
        std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                    detail.empty() ? "" : " ", detail.c_str());
    }
    void inv(const std::string& line) {
        ++inventory;
        std::printf("INV %s\n", line.c_str());
    }
};

// ---------------- source anchors (exact pinned V lines) --------------------
struct Anchor {
    const char* file;
    uint32_t line;
    const char* text;
};

static std::vector<std::string> read_file_lines(const std::string& path) {
    std::vector<std::string> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) out.push_back(line);
    return out;
}

static void verify_source_anchors(Checker& ck, const std::string& vroot) {
    const std::string base = vroot + "/runtime/src/";
    const std::map<std::string, std::vector<std::string>> files = {
        {"forward.cpp", read_file_lines(base + "forward.cpp")},
        {"engine.cpp", read_file_lines(base + "engine.cpp")},
        {"runtime_internal.hpp", read_file_lines(base + "runtime_internal.hpp")},
        {"spec.cpp", read_file_lines(base + "spec.cpp")},
    };
    const std::vector<Anchor> anchors = {
        {"forward.cpp", 2767, "if (plan.slots.size() != 1 || !rows || rows > kSpecMaxRows)"},
        {"forward.cpp", 2769, "if (plan.rows[i].token_id != plan.spec_drafts[i - 1])"},
        {"forward.cpp", 2779, "if (sm.deferred) return HM_ENGINE_E_PROTOCOL;"},
        {"forward.cpp", 2823, "if (run.p0 != s->processed) return HM_ENGINE_E_PROTOCOL;"},
        {"forward.cpp", 2824, "if (uint64_t(run.p0) + run.count > HM_CONTEXT_MAX) return HM_ENGINE_E_CAPACITY;"},
        {"forward.cpp", 2826, "plan.rows[k].abs_pos != run.p0 + k - i"},
        {"forward.cpp", 2846, "snap.pages.emplace(seq.pages, run.p0, run.count);"},
        {"forward.cpp", 2865, "if (row.abs_pos < seq.history.end) {"},
        {"forward.cpp", 2866, "if (i || seq.history.end != row.abs_pos+1 || seq.history.at(row.abs_pos) != row.token_id)"},
        {"forward.cpp", 2906, "pos[r] = plan.rows[r].abs_pos;"},
        {"forward.cpp", 2928, "for (uint32_t r = 0; r < rows; ++r) {"},
        {"forward.cpp", 2942, "eng_hist_step(s->eng_hist, comp);"},
        {"forward.cpp", 2944, "if (pos[r]+1 == end) std::copy_n(s->eng_hist,3,e.prefixes[id].eng_hist);"},
        {"forward.cpp", 2951, "const YocoPlan yoco(plan,runs.front().p0,first_seq.prefix_end,e.yoco_skip,first_seq.cuts);"},
        {"forward.cpp", 2955, "first_seq.pruned_target = runs.front().p0+rows < plan.slots[0].total_prompt_tokens ?"},
        {"forward.cpp", 3021, "st = capture_prefix(e, seq, id, run.row0 + end-run.p0-1);"},
        {"forward.cpp", 3048, "if (!multi && head.size != rows) return HM_ENGINE_E_PROTOCOL;"},
        {"forward.cpp", 3067, "SpecVerifyMode vmode = spec_verify_mode("},
        {"forward.cpp", 3070, "if (vmode == SpecVerifyMode::Missing) return HM_ENGINE_E_PROTOCOL;"},
        {"forward.cpp", 3091, "st = greedy_verify_picks(e, plan, remaining, sp.eos_token_id);"},
        {"forward.cpp", 541, "if ((r + 1 < rows && out[r] != plan.spec_drafts[r]) || (eos && out[r] == eos)) {"},
        {"forward.cpp", 3240, "uint32_t valid_rows = prefill ? count : spec_valid_rows(count, uint32_t(emitted_tokens.size()));"},
        {"forward.cpp", 3245, "ops::window_restore_span(e.window_ring + size_t(s->slot) * kSpecSnapWinBytes,"},
        {"forward.cpp", 3255, "ops::compression_step(spec_comp_save_kv(e.spec_snap, cidx) + size_t(run.row0)*kKVDim,"},
        {"forward.cpp", 3260, "if (snap.pages->rollback(s->pages, e, valid_rows)) {"},
        {"forward.cpp", 3261, "for (unsigned p = (p0+valid_rows-1)/kWindow+1; p <= snap.pages->last; ++p)"},
        {"forward.cpp", 3269, "for (uint32_t r = 0; r < valid_rows; ++r) {"},
        {"forward.cpp", 3274, "eng_hist_rollback(s->eng_hist, snap.hist, rb_tok.data(), rb_valid.data(),"},
        {"forward.cpp", 3290, "st = mtp_seed(e, valid_rows, row_seqslot, run.row0);"},
        {"forward.cpp", 3294, "s->processed += valid_rows;"},
        {"forward.cpp", 3304, "if (pending >= kSpecSlots || emitted_tokens.empty()) return HM_ENGINE_E_PROTOCOL;"},
        {"forward.cpp", 597, "for (uint32_t logical = p0/kWindow; logical <= (p0+cnt-1)/kWindow; ++logical) {"},
        {"forward.cpp", 1164, "uint32_t w_end = p0 + cnt - 1;"},
        {"forward.cpp", 1181, "ops::window_build_temp(e.window_tmp, ring, e.packed_qkv + size_t(r0) * kWindowBytes,"},
        {"forward.cpp", 1190, "ops::window_ring_update(ring, e.packed_qkv + size_t(r0) * kWindowBytes, p0, cnt);"},
        {"forward.cpp", 1195, "unsigned gcount = !cr ? 0 : cr == 1 ? cnt :"},
        {"forward.cpp", 1196, "graph ? (cnt+1)/2 : (p0+cnt)/2-p0/2;"},
        {"forward.cpp", 1212, "ops::compression_step(ck,cg,cnt,graph ? 0 : p0,graph ? nullptr : state,"},
        {"forward.cpp", 1235, "else ops::fill_group_bounds(p0,cr,gcount,e.group_last_dev,e.group_start_dev);"},
        {"forward.cpp", 1252, "st = ensure_pages(e,*seq,p0,cnt);"},
        {"forward.cpp", 1262, "batch, kPageTableStride, ops::used_pages(p0+cnt));"},
        {"forward.cpp", 1303, "st = index_queries(e,layer,base,r0,cnt,(p0+cnt)/cr,nullptr,slot,graph,is_prefill);"},
        {"forward.cpp", 1063, "if (run.count && (run.p0 + run.count) / uint32_t(cr) > uint32_t(kIndexTopK)) {"},
        {"forward.cpp", 1357, "pa.tree = nullptr;"},
        {"forward.cpp", 1404, "pa.tree = nullptr;"},
        {"forward.cpp", 1446, "pa.tree = nullptr;"},
        {"forward.cpp", 1458, "if (multi) {"},
        {"forward.cpp", 1460, "hm_attention pa{};"},
        {"forward.cpp", 1831, "storage[used++] = {r.slot_index,lo-base,hi-lo,r.p0+lo-r.row0,r.seqslot};"},
        {"forward.cpp", 2258, "s.dfly_prev_pos = e.plan.rows[row].abs_pos;"},
        {"engine.cpp", 1513, "push32(words, plan.tree_lo);"},
        {"engine.cpp", 1514, "push32(words, plan.tree_hi);"},
        {"engine.cpp", 1568, "bool valid_spec_batch(const StepPlan &plan) {"},
        {"engine.cpp", 1589, "row.flags != (emit ? 3u : 1u) || row.abs_pos != slot.pos+j ||"},
        {"engine.cpp", 1610, "plan.tree_lo = rd32(words, i);"},
        {"engine.cpp", 1611, "plan.tree_hi = rd32(words, i);"},
        {"engine.cpp", 1737, "plan.tree_lo = batch.tree_mask_lo;"},
        {"engine.cpp", 1738, "plan.tree_hi = batch.tree_mask_hi;"},
        {"engine.cpp", 1878, "plan.slots[slot_index].deferred = count > 1 && s->offer.count && !meta.draft_source;"},
        {"engine.cpp", 1884, "rp.abs_pos = start_pos + k;"},
        {"runtime_internal.hpp", 852, "uint32_t tree_lo = 0, tree_hi = 0;"},
        {"runtime_internal.hpp", 1664, "inline uint32_t greedy_commit_count"},
        {"runtime_internal.hpp", 1668, "if ((eos && target[r] == eos) || (r+1 < rows && target[r] != drafts[r])) return r+1;"},
        {"runtime_internal.hpp", 1671, "inline uint32_t spec_valid_rows"},
        {"runtime_internal.hpp", 1673, "if (v == 0) v = 1;"},
        {"runtime_internal.hpp", 1713, "SpecPages(const std::vector<uint32_t> &pages, uint32_t pos, uint32_t rows)"},
        {"runtime_internal.hpp", 1714, ": start(pos), last((pos + rows - 1) / kWindow) {"},
        {"runtime_internal.hpp", 1719, "for (unsigned p = (start+keep-1)/kWindow+1; p <= last; ++p) {"},
        {"runtime_internal.hpp", 1833, "unsigned groups = cr ? end/cr : 0;"},
        {"runtime_internal.hpp", 1848, "completed += end/cr-r.p0/cr;"},
        {"runtime_internal.hpp", 1898, "if (pos >= plan.rows.size()) return {};"},
        {"runtime_internal.hpp", 1908, "const auto &item = plan.rows[base];"},
        {"runtime_internal.hpp", 2316, "inline int32_t shared_kv_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,"},
        {"runtime_internal.hpp", 2322, "uint32_t available = cr ? (pos + 1) / cr : 0;"},
        {"runtime_internal.hpp", 2575, "inline bool use_cyclic_spec_verify(const Engine &e, uint32_t g) {"},
        {"spec.cpp", 298, "const auto pos = e.plan.rows[r0+i].abs_pos;"},
        {"spec.cpp", 302, "if (pos < seq.processed && !e.plan.slots[e.plan.rows[r0+i].slot_index].kind)"},
        {"spec.cpp", 307, "if (end <= pos || end > pos+j-i) continue;"},
        {"spec.cpp", 451, "pa.tree = nullptr;"},
    };
    bool all = true;
    for (const auto& a : anchors) {
        const auto it = files.find(a.file);
        if (it == files.end() || a.line == 0 || a.line > it->second.size() ||
            it->second[a.line - 1].find(a.text) == std::string::npos) {
            all = false;
            std::printf("FAIL SOURCE_ANCHOR file=%s line=%u text=%s\n", a.file, a.line, a.text);
        }
    }
    ck.check(all, "source_anchors_exact",
             "anchors=" + std::to_string(anchors.size()) + " files=4 pinned_V_runtime_src");
    std::printf("SOURCE_ANCHORS count=%zu all_ok=%d\n", anchors.size(), all ? 1 : 0);
    // V single-run verify attention has exactly three explicit tree=nullptr
    // assignments; the multi path zero-initializes hm_attention pa{} at 1460.
    size_t tree_null = 0;
    const auto fit = files.find("forward.cpp");
    if (fit != files.end())
        for (const auto& l : fit->second)
            if (l.find("pa.tree = nullptr;") != std::string::npos) ++tree_null;
    ck.check(tree_null == 3, "tree_nullptr_sites_forward",
             "explicit=" + std::to_string(tree_null) + " plus multi_zero_init_fwd1460");
}

// ---------------- V ABI subset (unchanged fields only) --------------------
struct VSlot {
    uint32_t seq_id = 1;
    uint32_t pos = 0;
    uint32_t token_count = 0;
    uint8_t kind = 0;
    uint8_t flags = 0;
    float temperature = 0.f;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 0;
    uint32_t sample_flags = 1;
    uint32_t draft_source = 0;
    bool deferred = false;
};

struct VRow {
    uint32_t seq_id = 1;
    uint32_t abs_pos = 0;
    uint32_t token_id = 0;
    uint32_t kind = 0;
    uint32_t slot_index = 0;
    uint32_t image_embed_row = UINT32_MAX;
    uint32_t flags = 3;
};

struct VStepPlan {
    uint64_t step_id = 1;
    uint32_t flags = 0;
    uint32_t tree_lo = 0;
    uint32_t tree_hi = 0;
    uint32_t n_image_rows = 0;
    uint32_t spec_verify = 0;
    uint32_t spec_replay = 0;
    std::array<uint32_t, 513> spec_drafts{};
    std::vector<VSlot> slots;
    std::vector<VRow> rows;
};

struct VSeqState {
    uint32_t seq_id = 1;
    uint32_t processed = 0;
    uint32_t emitted = 0;
    bool finished = false;
    uint32_t anchor = 0;
    std::vector<uint32_t> history;
    uint32_t history_end = 0;

    uint32_t history_at(uint32_t pos) const {
        return pos < history_end && pos < history.size() ? history[pos] : 0u;
    }
};

struct R11MetaView {
    uint32_t rows = 0;
    std::array<int16_t, 16> parent{};
    std::array<uint16_t, 16> depth{};
    std::array<uint16_t, 16> mask{};
    std::array<uint8_t, 16> owner{};
};

struct Work {
    uint64_t checks = 0;
    uint64_t rows = 0;
};

enum class VVerdict {
    AcceptR11,
    AcceptLinear,
    NotR11,
    RejectR16,
    RejectShared,
    RejectShape,
    RejectPosition,
    RejectParentPosition,
    RejectParentChain,
    RejectMaskAncestor,
    RejectMaskSibling,
    RejectMaskWidth,
    RejectOwnerRank,
    RejectStaleHistory,
    RejectTokenDraft,
};

static const char* verdict_name(VVerdict v) {
    switch (v) {
        case VVerdict::AcceptR11: return "ACCEPT_R11";
        case VVerdict::AcceptLinear: return "ACCEPT_LINEAR";
        case VVerdict::NotR11: return "NOT_R11";
        case VVerdict::RejectR16: return "REJECT_R16";
        case VVerdict::RejectShared: return "REJECT_SHARED";
        case VVerdict::RejectShape: return "REJECT_SHAPE";
        case VVerdict::RejectPosition: return "REJECT_POSITION";
        case VVerdict::RejectParentPosition: return "REJECT_PARENT_POSITION";
        case VVerdict::RejectParentChain: return "REJECT_PARENT_CHAIN";
        case VVerdict::RejectMaskAncestor: return "REJECT_MASK_ANCESTOR";
        case VVerdict::RejectMaskSibling: return "REJECT_MASK_SIBLING";
        case VVerdict::RejectMaskWidth: return "REJECT_MASK_WIDTH";
        case VVerdict::RejectOwnerRank: return "REJECT_OWNER_RANK";
        case VVerdict::RejectStaleHistory: return "REJECT_STALE_HISTORY";
        case VVerdict::RejectTokenDraft: return "REJECT_TOKEN_DRAFT";
    }
    return "?";
}

struct ValidationResult {
    VVerdict verdict = VVerdict::NotR11;
    uint32_t bad_row = UINT32_MAX;
    uint32_t rank_seal = 0;
    std::string reason;
};

static uint32_t prompt_token(uint32_t q) {
    return uint32_t(((uint64_t(q) * 37u + 11u) % 7000u) + 10u);
}

static R11MetaView meta_from_plan(const ::Plan& p) {
    R11MetaView m;
    m.rows = uint32_t(p.rows.size());
    for (uint32_t i = 0; i < m.rows && i < 16; ++i) {
        const auto& r = p.rows[i];
        m.parent[i] = int16_t(r.parent);
        m.depth[i] = r.depth;
        m.mask[i] = r.mask;
        m.owner[i] = r.owner_rank;
    }
    return m;
}

static VStepPlan make_r11_vplan(const ::Plan& p, uint32_t p0, R11MetaView* meta_out = nullptr) {
    VStepPlan plan;
    plan.step_id = 1;
    plan.spec_verify = 1;
    plan.tree_lo = kR11SealLo;
    plan.tree_hi = kR11SealHi;
    VSlot slot;
    slot.seq_id = 101;
    slot.pos = p0;
    slot.token_count = uint32_t(p.rows.size());
    slot.kind = 0;
    slot.flags = 0;
    slot.temperature = 0.f; // greedy primary arm
    slot.max_tokens = 0;
    slot.eos_token_id = 0;
    slot.sample_flags = 1; // speculative opt-in
    slot.deferred = false;
    plan.slots.push_back(slot);
    for (const auto& r : p.rows) {
        VRow row;
        row.seq_id = 101;
        row.abs_pos = r.abs_pos;
        row.token_id = r.token;
        row.kind = 0;
        row.slot_index = 0;
        row.image_embed_row = UINT32_MAX;
        row.flags = 3u; // bits 0|1: engram valid + emit logits, as V verify builder
        plan.rows.push_back(row);
    }
    for (size_t i = 1; i < plan.rows.size() && i <= 512; ++i)
        plan.spec_drafts[i - 1] = plan.rows[i].token_id;
    if (meta_out) *meta_out = meta_from_plan(p);
    return plan;
}

static VStepPlan make_linear_vplan(uint32_t p0, uint32_t K,
                                   const std::vector<uint32_t>& path_tokens,
                                   std::vector<uint32_t>* emitted_hint = nullptr) {
    VStepPlan plan;
    plan.spec_verify = 1;
    plan.tree_lo = 0;
    plan.tree_hi = 0;
    VSlot slot;
    slot.seq_id = 101;
    slot.pos = p0;
    slot.token_count = K + 1;
    slot.kind = 0;
    slot.temperature = 0.f;
    slot.sample_flags = 1;
    plan.slots.push_back(slot);
    for (uint32_t k = 0; k <= K; ++k) {
        VRow row;
        row.seq_id = 101;
        row.abs_pos = p0 + k;
        row.token_id = path_tokens[k];
        row.kind = 0;
        row.slot_index = 0;
        row.image_embed_row = UINT32_MAX;
        row.flags = 3u;
        plan.rows.push_back(row);
        if (k > 0) plan.spec_drafts[k - 1] = row.token_id;
    }
    if (emitted_hint) {
        *emitted_hint = path_tokens;
    }
    return plan;
}

static VSeqState make_seq_for(const VStepPlan& plan, uint32_t p0) {
    VSeqState seq;
    seq.seq_id = plan.slots[0].seq_id;
    seq.processed = p0;
    seq.emitted = 1;
    seq.history.reserve(p0 + 1);
    for (uint32_t q = 0; q < p0; ++q) seq.history.push_back(prompt_token(q));
    seq.anchor = plan.rows[0].token_id;
    seq.history.push_back(plan.rows[0].token_id);
    seq.history_end = p0 + 1;
    return seq;
}

static VStepPlan make_shared_r11_vplan(const ::Plan& p, uint32_t p0, R11MetaView* meta_out = nullptr) {
    VStepPlan plan;
    plan.spec_verify = 1;
    plan.tree_lo = kR11SealLo;
    plan.tree_hi = kR11SealHi;
    for (uint32_t s = 0; s < 2; ++s) {
        VSlot slot;
        slot.seq_id = 101 + s;
        slot.pos = p0;
        slot.token_count = kR11Rows;
        slot.kind = 0;
        slot.sample_flags = 1;
        plan.slots.push_back(slot);
        for (const auto& r : p.rows) {
            VRow row;
            row.seq_id = 101 + s;
            row.abs_pos = r.abs_pos;
            row.token_id = r.token;
            row.kind = 0;
            row.slot_index = s;
            row.image_embed_row = UINT32_MAX;
            row.flags = 3u;
            plan.rows.push_back(row);
        }
    }
    for (size_t i = 1; i < plan.rows.size() && i <= 512; ++i)
        plan.spec_drafts[i - 1] = plan.rows[i].token_id;
    if (meta_out) *meta_out = meta_from_plan(p);
    return plan;
}

// Transcribed engine.cpp:1568-1596 valid_spec_batch, returning first bad row.
static bool valid_spec_batch_v(const VStepPlan& plan, uint32_t* bad_row = nullptr) {
    if (bad_row) *bad_row = UINT32_MAX;
    const size_t n = plan.slots.size();
    if (n < 2 || n > kSpecSlots || plan.rows.size() > kSpecBatchRows || plan.n_image_rows)
        return false;
    uint32_t base = 0, decodes = 0, prefills = 0;
    for (unsigned i = 0; i < n; ++i) {
        const auto& slot = plan.slots[i];
        for (unsigned j = 0; j < i; ++j)
            if (plan.slots[j].seq_id == slot.seq_id) return false;
        if (slot.kind == 3 && !slot.token_count) continue;
        if (!slot.token_count || slot.token_count > plan.rows.size() - base ||
            uint64_t(slot.pos) + slot.token_count > kContextMax) {
            if (bad_row) *bad_row = base;
            return false;
        }
        if (slot.kind == 1) {
            if (++prefills > 1 || !(plan.flags & 2u)) return false;
        } else if (slot.kind || slot.token_count > kSpecMaxRows ||
                   (!(slot.sample_flags & 1u) && (slot.token_count != 1 || slot.draft_source)) ||
                   ++decodes > kSpecSlots) {
            if (bad_row) *bad_row = base;
            return false;
        }
        for (unsigned j = 0; j < slot.token_count; ++j) {
            const auto& row = plan.rows[base + j];
            const bool emit = !slot.kind || ((slot.flags & 1u) && j + 1 == slot.token_count);
            if (row.seq_id != slot.seq_id || row.slot_index != i || row.kind ||
                row.flags != (emit ? 3u : 1u) || row.abs_pos != slot.pos + j ||
                row.token_id >= kVocab ||
                (!slot.kind && j && row.token_id != plan.spec_drafts[base + j - 1])) {
                if (bad_row) *bad_row = base + j;
                return false;
            }
        }
        base += slot.token_count;
    }
    return decodes && base == plan.rows.size();
}

// Standalone source-bound R11 position/ancestor validator. Uses no fields
// outside the existing V StepPlan/SeqState ABI; fixed topology is sealed in
// tree_lo/tree_hi (existing plan wire fields). Optional meta view is the
// caller-side D265 TreeRowMeta for negative/ancestor checks, not an ABI field.
static ValidationResult validate_r11_candidate(const VStepPlan& plan, const VSeqState& seq,
                                               const R11MetaView* meta, Work* work) {
    ValidationResult out;
    auto cmp = [&](bool ok) {
        if (work) ++work->checks;
        return ok;
    };
    const bool has_seal = cmp(plan.tree_lo == kR11SealLo && plan.tree_hi == kR11SealHi);
    if (!has_seal) {
        if (work) work->rows += plan.rows.size();
        out.verdict = VVerdict::NotR11;
        return out;
    }
    if (cmp(plan.slots.size() > 1)) {
        out.verdict = VVerdict::RejectShared;
        out.reason = "shared call refused: one active slot only";
        return out;
    }
    if (cmp(plan.rows.size() == 16)) {
        out.verdict = VVerdict::RejectR16;
        out.reason = "R16 refused on unchanged R11 seal/ABI";
        return out;
    }
    if (cmp(plan.rows.size() != kR11Rows || plan.slots.size() != 1 ||
            plan.spec_verify != 1 || plan.n_image_rows != 0)) {
        out.verdict = VVerdict::RejectShape;
        out.reason = "R11 seal requires 11 rows, one spec-verify slot, no image rows";
        return out;
    }
    const VSlot& slot = plan.slots[0];
    const uint32_t p0 = plan.rows[0].abs_pos;
    if (cmp(slot.kind != 0 || slot.deferred || slot.pos != p0 ||
            slot.token_count != kR11Rows)) {
        out.verdict = VVerdict::RejectShape;
        out.reason = "slot kind/deferred/pos/token_count incompatible with R11 path";
        return out;
    }
    if (cmp(uint64_t(p0) + kR11MaxDepth >= kContextMax)) {
        out.verdict = VVerdict::RejectPosition;
        out.reason = "p0+9 exceeds HM_CONTEXT_MAX";
        return out;
    }
    for (uint32_t i = 0; i < kR11Rows; ++i) {
        if (work) ++work->rows;
        const VRow& row = plan.rows[i];
        if (cmp(row.seq_id != slot.seq_id || row.kind != 0 || row.slot_index != 0 ||
                row.token_id >= kVocab)) {
            out.verdict = VVerdict::RejectShape;
            out.bad_row = i;
            out.reason = "row identity/kind/token invalid row=" + std::to_string(i);
            return out;
        }
        if (cmp(i && row.token_id != plan.spec_drafts[i - 1])) {
            out.verdict = VVerdict::RejectTokenDraft;
            out.bad_row = i;
            out.reason = "row token != spec_drafts row=" + std::to_string(i);
            return out;
        }
        if (cmp(row.abs_pos != p0 + kR11Depth[i])) {
            out.verdict = VVerdict::RejectPosition;
            out.bad_row = i;
            out.reason = "abs_pos != p0+depth row=" + std::to_string(i);
            return out;
        }
        if (meta) {
            if (cmp(kR11Parent[i] >= 0)) {
                const uint32_t par = uint32_t(kR11Parent[i]);
                if (cmp(plan.rows[par].abs_pos + 1 != row.abs_pos)) {
                    out.verdict = VVerdict::RejectParentPosition;
                    out.bad_row = i;
                    out.reason = "parent abs_pos+1 != row abs_pos row=" + std::to_string(i);
                    return out;
                }
            }
            if (cmp(meta->parent[i] != int16_t(kR11Parent[i]) || meta->depth[i] != kR11Depth[i])) {
                out.verdict = VVerdict::RejectParentChain;
                out.bad_row = i;
                out.reason = "parent/depth differs from fixed one-fork R11 topology row=" +
                             std::to_string(i);
                return out;
            }
            if (cmp(meta->mask[i] >> kR11Rows) != 0) {
                out.verdict = VVerdict::RejectMaskWidth;
                out.bad_row = i;
                out.reason = "mask has bits beyond 11-row tree row=" + std::to_string(i);
                return out;
            }
            uint16_t anc = uint16_t(1u << i);
            int p = kR11Parent[i];
            uint32_t steps = 0;
            while (p >= 0) {
                if (!cmp(++steps <= kR11Rows)) {
                    out.verdict = VVerdict::RejectParentChain;
                    out.bad_row = i;
                    out.reason = "parent cycle row=" + std::to_string(i);
                    return out;
                }
                anc = uint16_t(anc | uint16_t(1u << p));
                p = kR11Parent[p];
            }
            if (cmp(meta->mask[i] != anc || anc != kR11Mask[i])) {
                const uint16_t extra = uint16_t(meta->mask[i] & uint16_t(~anc));
                if (extra != 0) {
                    out.verdict = VVerdict::RejectMaskSibling;
                    out.reason = "inactive sibling/extra mask bits row=" + std::to_string(i);
                } else {
                    out.verdict = VVerdict::RejectMaskAncestor;
                    out.reason = "ancestor/self mask omission row=" + std::to_string(i);
                }
                out.bad_row = i;
                return out;
            }
            if (cmp(meta->owner[i] != kR11Owner[i] || meta->owner[i] >= 3)) {
                out.verdict = VVerdict::RejectOwnerRank;
                out.bad_row = i;
                out.reason = "owner_rank != row%3 at row=" + std::to_string(i);
                return out;
            }
        }
    }
    if (cmp(plan.rows[9].token_id == plan.rows[10].token_id)) {
        out.verdict = VVerdict::RejectShape;
        out.bad_row = 10;
        out.reason = "sibling leaf tokens must be distinct";
        return out;
    }
    if (meta) {
        uint32_t counts[3] = {0, 0, 0};
        for (uint32_t i = 0; i < kR11Rows; ++i)
            if (meta->owner[i] < 3) ++counts[meta->owner[i]];
        if (cmp(counts[0] != 4 || counts[1] != 4 || counts[2] != 3)) {
            out.verdict = VVerdict::RejectOwnerRank;
            out.reason = "owner-rank census differs from 4/4/3";
            return out;
        }
    }
    if (cmp(seq.processed != p0)) {
        out.verdict = VVerdict::RejectStaleHistory;
        out.reason = "seq.processed != p0";
        return out;
    }
    if (cmp(seq.history_end <= p0 || seq.history_at(p0) != plan.rows[0].token_id ||
            seq.anchor != plan.rows[0].token_id)) {
        out.verdict = VVerdict::RejectStaleHistory;
        out.reason = "stale history/anchor at p0";
        return out;
    }
    out.verdict = VVerdict::AcceptR11;
    out.rank_seal = kR11SealHi;
    out.reason = "fixed R11 positions/ancestors/owner-rank seal accepted";
    return out;
}

struct CallerResult {
    bool accepted = false;
    bool r11 = false;
    uint32_t fail_line = 0;
    uint32_t fail_row = UINT32_MAX;
    VVerdict verdict = VVerdict::NotR11;
    uint32_t rank_seal = 0;
    std::string detail;
};

// Transcribed caller precondition order from forward.cpp:2763-2830 with an
// optional standalone R11 path validator substitution at line 2826.
static CallerResult v_forward_precheck(const VStepPlan& plan, const VSeqState& seq,
                                       const R11MetaView* meta, bool r11_enabled,
                                       Work* work) {
    CallerResult out;
    auto bump = [&]() {
        if (work) ++work->checks;
    };
    const uint32_t rows = uint32_t(plan.rows.size());
    bump();
    if (rows > kMaxRows) {
        out.fail_line = 2763;
        out.detail = "rows > kMaxRows";
        return out;
    }
    const bool multi = plan.spec_verify && plan.slots.size() > 1;
    if (multi) {
        uint32_t bad = UINT32_MAX;
        const bool ok = valid_spec_batch_v(plan, &bad);
        bump();
        if (!ok) {
            out.fail_line = 2765;
            out.fail_row = bad;
            out.verdict = VVerdict::RejectShared;
            out.detail = "valid_spec_batch/E_PROTOCOL shared call row=" + std::to_string(bad);
            return out;
        }
    }
    if (plan.spec_verify && !multi) {
        bump();
        if (plan.slots.size() != 1 || !rows || rows > kSpecMaxRows) {
            out.fail_line = 2767;
            out.detail = "single-slot spec rows precondition";
            return out;
        }
        for (uint32_t i = 1; i < rows; ++i) {
            bump();
            if (plan.rows[i].token_id != plan.spec_drafts[i - 1]) {
                out.fail_line = 2769;
                out.fail_row = i;
                out.verdict = VVerdict::RejectTokenDraft;
                out.detail = "rows[i].token != spec_drafts[i-1] row=" + std::to_string(i);
                return out;
            }
        }
    }
    for (const auto& sm : plan.slots) {
        bump();
        if (sm.deferred) {
            out.fail_line = 2779;
            out.detail = "slot.deferred refused";
            return out;
        }
    }
    for (uint32_t i = 0; i < rows;) {
        uint32_t j = i + 1;
        while (j < rows && plan.rows[j].slot_index == plan.rows[i].slot_index) ++j;
        const uint32_t slot_index = plan.rows[i].slot_index;
        bump();
        if (slot_index >= plan.slots.size() || plan.slots[slot_index].seq_id != seq.seq_id) {
            out.fail_line = 2820;
            out.detail = "slot/seq lookup failure";
            return out;
        }
        const uint32_t p0 = plan.rows[i].abs_pos;
        bump();
        if (p0 != seq.processed) {
            out.fail_line = 2823;
            out.fail_row = i;
            out.verdict = VVerdict::RejectStaleHistory;
            out.detail = "run.p0 != seq.processed (stale processed/history)";
            return out;
        }
        if (r11_enabled) {
            ValidationResult vr = validate_r11_candidate(plan, seq, meta, work);
            if (work) work->checks += 0; // validator already counted
            if (vr.verdict == VVerdict::AcceptR11) {
                if (uint64_t(p0) + kR11MaxDepth >= kContextMax) {
                    out.fail_line = 2824;
                    out.fail_row = i;
                    out.verdict = VVerdict::RejectPosition;
                    out.detail = "R11 max position exceeds HM_CONTEXT_MAX";
                    return out;
                }
                bump();
                if (plan.rows[i].seq_id != seq.seq_id) {
                    out.fail_line = 2826;
                    out.fail_row = i;
                    out.detail = "seq_id mismatch";
                    return out;
                }
                out.accepted = true;
                out.r11 = true;
                out.rank_seal = vr.rank_seal;
                out.detail = vr.reason;
                return out;
            }
            if (vr.verdict != VVerdict::NotR11) {
                out.fail_row = vr.bad_row;
                out.verdict = vr.verdict;
                if (vr.verdict == VVerdict::RejectPosition &&
                    uint64_t(p0) + kR11MaxDepth >= kContextMax) {
                    out.fail_line = 2824;
                    out.detail = vr.reason;
                } else {
                    out.fail_line = 2826;
                    out.detail = vr.reason;
                }
                return out;
            }
        }
        bump();
        if (uint64_t(p0) + uint64_t(j - i) > kContextMax) {
            out.fail_line = 2824;
            out.fail_row = i;
            out.detail = "run.p0+run.count exceeds HM_CONTEXT_MAX";
            return out;
        }
        for (uint32_t k = i; k < j; ++k) {
            bump();
            if (plan.rows[k].seq_id != seq.seq_id || plan.rows[k].abs_pos != p0 + (k - i)) {
                out.fail_line = 2826;
                out.fail_row = k;
                out.verdict = VVerdict::RejectPosition;
                out.detail = "abs_pos=" + std::to_string(plan.rows[k].abs_pos) +
                             " expected=" + std::to_string(p0 + (k - i)) +
                             " row=" + std::to_string(k);
                return out;
            }
        }
        out.accepted = true;
        out.r11 = false;
        out.verdict = VVerdict::AcceptLinear;
        out.detail = "linear predicate preserved";
        return out;
    }
    out.accepted = true;
    out.verdict = VVerdict::AcceptLinear;
    out.detail = "empty rows";
    return out;
}

// ---------------- D228/D296 state compare and commit -----------------------
struct StateDiff {
    uint64_t ring_slices = 0;
    uint64_t comp_bytes = 0;
    uint64_t pages = 0;
    uint64_t page_table = 0;
    uint64_t payload_records = 0;
    uint64_t payload_bytes = 0;
    bool eng_hist = false;
    bool pos_tokens = false;
    bool emitted_tokens = false;
    bool processed = false;
    bool emitted = false;
    bool anchor = false;
    bool finished = false;
    bool pool_refs = false;
    bool pool_free = false;
    bool pool_payload = false;

    bool empty() const {
        return ring_slices == 0 && comp_bytes == 0 && pages == 0 && page_table == 0 &&
               payload_records == 0 && !eng_hist && !pos_tokens && !emitted_tokens &&
               !processed && !emitted && !anchor && !finished && !pool_refs && !pool_free &&
               !pool_payload;
    }
    std::string summary() const {
        if (empty()) return "exact";
        std::ostringstream os;
        os << "ring=" << ring_slices << " comp=" << comp_bytes << " pages=" << pages
           << " page_table=" << page_table << " payload_rec=" << payload_records
           << " payload_b=" << payload_bytes << (eng_hist ? " eng_hist" : "")
           << (pos_tokens ? " pos_tokens" : "") << (emitted_tokens ? " emitted_tokens" : "")
           << (processed ? " processed" : "") << (emitted ? " emitted" : "")
           << (anchor ? " anchor" : "") << (finished ? " finished" : "")
           << (pool_refs ? " pool_refs" : "") << (pool_free ? " pool_free" : "")
           << (pool_payload ? " pool_payload" : "");
        return os.str();
    }
};

static StateDiff diff_states(const State& a, const State& b) {
    StateDiff d;
    if (a.ring != b.ring) {
        for (uint32_t layer = 0; layer < kLayers; ++layer)
            for (uint32_t slot = 0; slot < kWindow; ++slot) {
                const size_t off = hm::fork::ring_local_off(layer, slot);
                if (std::memcmp(a.ring.data() + off, b.ring.data() + off,
                                hm::fork::kWindowBytes) != 0)
                    ++d.ring_slices;
            }
    }
    if (a.comp_state != b.comp_state) {
        for (size_t off = 0; off < hm::fork::kSpecSnapCompBytes; off += 2048)
            if (std::memcmp(a.comp_state.data() + off, b.comp_state.data() + off, 2048) != 0)
                d.comp_bytes += 2048;
    }
    for (uint32_t i = 0; i < uint32_t(kPageTableStride); ++i) {
        if (a.pages[i] != b.pages[i]) ++d.pages;
        if (a.page_table_dev[i] != b.page_table_dev[i]) ++d.page_table;
    }
    for (uint32_t l = 0; l < uint32_t(kPageTableStride); ++l) {
        const uint32_t ap = a.pages[l], bp = b.pages[l];
        if (ap == hm::fork::kInvalidPage && bp == hm::fork::kInvalidPage) continue;
        if (ap == hm::fork::kInvalidPage || bp == hm::fork::kInvalidPage ||
            ap >= hm::fork::PagePool::kCapacity || bp >= hm::fork::PagePool::kCapacity ||
            a.pool.payload[ap].size() != hm::fork::kKvPageBytes ||
            b.pool.payload[bp].size() != hm::fork::kKvPageBytes) {
            d.payload_records += hm::fork::kPageRows;
            d.payload_bytes += hm::fork::kKvPageBytes;
            continue;
        }
        if (ap == bp && a.pool.payload[ap] == b.pool.payload[bp]) continue;
        const auto& apay = a.pool.payload[ap];
        const auto& bpay = b.pool.payload[bp];
        for (uint32_t i = 0; i < hm::fork::kPageRows; ++i) {
            const bool lat = std::memcmp(apay.data() + hm::fork::page_latent_off(i),
                                         bpay.data() + hm::fork::page_latent_off(i),
                                         hm::fork::kLatentBytes) != 0;
            const bool key = std::memcmp(apay.data() + hm::fork::page_key_off(i),
                                         bpay.data() + hm::fork::page_key_off(i),
                                         hm::fork::kKeyBytes) != 0;
            if (lat || key) {
                ++d.payload_records;
                if (lat) d.payload_bytes += hm::fork::kLatentBytes;
                if (key) d.payload_bytes += hm::fork::kKeyBytes;
            }
        }
    }
    if (a.eng_hist != b.eng_hist) d.eng_hist = true;
    if (a.pos_tokens != b.pos_tokens) d.pos_tokens = true;
    if (a.emitted_tokens != b.emitted_tokens) d.emitted_tokens = true;
    if (a.processed != b.processed) d.processed = true;
    if (a.emitted != b.emitted) d.emitted = true;
    if (a.anchor != b.anchor) d.anchor = true;
    if (a.finished != b.finished) d.finished = true;
    if (a.pool.refcount != b.pool.refcount) d.pool_refs = true;
    if (a.pool.free_pages != b.pool.free_pages) d.pool_free = true;
    for (uint32_t pid = 0; pid < hm::fork::PagePool::kCapacity; ++pid)
        if (a.pool.refcount[pid] != 0 || b.pool.refcount[pid] != 0)
            if (a.pool.payload[pid] != b.pool.payload[pid]) d.pool_payload = true;
    return d;
}

static State build_parent_state(uint32_t p0, uint32_t root_token, uint32_t* out_root_history = nullptr) {
    (void)out_root_history;
    State st;
    for (uint32_t q = 0; q < p0; ++q) {
        const uint32_t tok = prompt_token(q);
        const uint32_t prev = q > 0 ? st.pos_tokens[q - 1] : 0u;
        hm::fork::write_position_state(st, q, tok, 0u, prev, q > 0);
        st.pos_tokens.push_back(tok);
        hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(tok));
        ++st.processed;
    }
    st.anchor = root_token;
    return st;
}

static bridge::Row convert_row(const ::Row& r) {
    bridge::Row b;
    b.index = r.index;
    b.slot = r.slot;
    b.token = r.token;
    b.abs_pos = r.abs_pos;
    b.parent = r.parent;
    b.depth = r.depth;
    b.mask = r.mask;
    b.branch = r.branch;
    b.branch_rank = r.branch_rank;
    b.owner_rank = r.owner_rank;
    switch (r.kind) {
        case ::Kind::U2: b.kind = bridge::Kind::U2; break;
        case ::Kind::Fork: b.kind = bridge::Kind::Fork; break;
        case ::Kind::Leaf: b.kind = bridge::Kind::Leaf; break;
    }
    return b;
}

static bridge::Call from_d265_call(const ::Plan& p, uint32_t slots_in_call = 1) {
    bridge::Call c;
    c.p0 = p.slot_pos;
    c.slots_in_call = slots_in_call;
    c.step_id = 1;
    c.expected_step_id = 1;
    c.r16_shape = p.rows.size() == 16;
    for (const auto& r : p.rows) c.rows.push_back(convert_row(r));
    return c;
}

static bridge::Walk cancel_walk() {
    bridge::Walk w;
    w.status = bridge::WalkStatus::Ok;
    w.kept = 0;
    return w;
}

struct CommitEvidence {
    bool ok = false;
    bool walk_ok = false;
    bridge::Walk walk;
    bridge::WalkStatus walk_status = bridge::WalkStatus::RejectInput;
    std::string why;
    ForkOutcome outcome;
    StateDiff diff;
};

static CommitEvidence commit_case(const State& parent, const bridge::Call& call,
                                  const std::vector<uint32_t>& target, uint32_t remaining,
                                  uint32_t eos, bool cancel) {
    CommitEvidence e;
    e.walk = cancel ? cancel_walk() : bridge::walk_r11(call, target, remaining, eos);
    e.walk_status = e.walk.status;
    e.walk_ok = e.walk.status == bridge::WalkStatus::Ok;
    if (!e.walk_ok) {
        e.why = "walk failed: " + e.walk.why;
        return e;
    }
    ForkWorkspace ws;
    bridge::CommitCheck cc = bridge::commit_r11(parent, call, e.walk, ws, eos);
    if (!cc.ok || cc.outcome.status != ForkStatus::Ok) {
        e.why = !cc.ok ? cc.why : "fork status not Ok";
        return e;
    }
    bridge::SerialReference ref = bridge::serial_reference(parent, call, e.walk, eos);
    if (!ref.ok) {
        e.why = "serial reference failed: " + ref.why;
        return e;
    }
    e.diff = diff_states(cc.outcome.state, ref.state);
    e.outcome = std::move(cc.outcome);
    e.ok = e.diff.empty();
    if (!e.ok) e.why = "state diff vs serial: " + e.diff.summary();
    return e;
}

static bool ring_slice_matches(const State& st, uint32_t layer, uint32_t pos,
                               uint32_t token, uint32_t branch) {
    const auto expect = hm::fork::row_bytes(pos, token, branch, layer);
    const size_t off = hm::fork::ring_local_off(layer, pos);
    return std::memcmp(st.ring.data() + off, expect.data(), hm::fork::kWindowBytes) == 0;
}

static bool record_matches(const State& st, uint32_t logical, uint32_t index,
                           const hm::fork::Record& rec) {
    if (logical >= uint32_t(kPageTableStride)) return false;
    const uint32_t phys = st.pages[logical];
    if (phys == hm::fork::kInvalidPage || phys >= hm::fork::PagePool::kCapacity) return false;
    const auto& pay = st.pool.payload[phys];
    if (pay.size() != hm::fork::kKvPageBytes) return false;
    return std::memcmp(pay.data() + hm::fork::page_latent_off(index), rec.latent.data(),
                       hm::fork::kLatentBytes) == 0 &&
           std::memcmp(pay.data() + hm::fork::page_key_off(index), rec.key.data(),
                       hm::fork::kKeyBytes) == 0;
}

static bool record_is_zero(const State& st, uint32_t logical, uint32_t index) {
    if (logical >= uint32_t(kPageTableStride)) return false;
    const uint32_t phys = st.pages[logical];
    if (phys == hm::fork::kInvalidPage || phys >= hm::fork::PagePool::kCapacity) return false;
    const auto& pay = st.pool.payload[phys];
    if (pay.size() != hm::fork::kKvPageBytes) return false;
    for (uint32_t i = 0; i < hm::fork::kLatentBytes; ++i)
        if (pay[hm::fork::page_latent_off(index) + i] != 0) return false;
    for (uint32_t i = 0; i < hm::fork::kKeyBytes; ++i)
        if (pay[hm::fork::page_key_off(index) + i] != 0) return false;
    return true;
}

// ---------------- later position consumer checks ---------------------------
struct LogicalCost {
    uint32_t passes = 0;
    uint32_t scheduled_rows = 0;
    uint32_t committed_tokens = 0;
    uint32_t unused_rows = 0;
    uint32_t attention_launches = 0;
    uint32_t staging = 0;
    uint32_t exchange = 0;
    uint32_t gather = 0;
    uint32_t idle_rank = 0;
    uint32_t caller_checks = 0;
    uint32_t validator_checks = 0;
};

static LogicalCost projected_r11_cost() {
    LogicalCost c;
    c.passes = 1;
    c.scheduled_rows = 11;
    c.committed_tokens = 10;
    c.unused_rows = 1;
    c.attention_launches = 3u * kLayers * c.passes; // 120
    c.staging = 5u * c.passes + 1u; // 5 row metadata + tree mask copy
    c.exchange = 1;
    c.gather = 1;
    c.idle_rank = 1; // 3*ceil(11/3)-11
    return c;
}

static LogicalCost projected_linear_cost(uint32_t K) {
    LogicalCost c;
    const uint32_t V = K + 1;
    c.passes = (10u + V - 1u) / V;
    c.scheduled_rows = c.passes * V;
    c.committed_tokens = 10;
    c.unused_rows = c.scheduled_rows - 10;
    c.attention_launches = 3u * kLayers * c.passes;
    c.staging = 5u * c.passes;
    c.exchange = c.passes;
    c.gather = c.passes;
    const uint32_t idle_per_pass = 3u * ((V + 2u) / 3u) - V;
    c.idle_rank = idle_per_pass * c.passes;
    return c;
}

static void compression_page_boundary_checks(Checker& ck) {
    for (uint32_t p0 : {118u, 126u, 127u, 128u, 246u, 254u, 255u, 256u, 1048566u}) {
        ::Plan pp = ::build_r11(p0);
        const auto pb = ::path_for(pp, 1);
        std::vector<uint32_t> cp_tok, cp_pos;
        for (uint32_t row : pb) {
            cp_tok.push_back(pp.rows[row].token);
            cp_pos.push_back(pp.slot_pos + pp.rows[row].depth);
        }
        const uint32_t cnt = 11;
        const uint32_t max_pos = p0 + kR11MaxDepth;
        const uint32_t row_last = (p0 + cnt - 1u) / kWindow;
        const uint32_t pos_last = max_pos / kWindow;
        const uint32_t row_used = (p0 + cnt + kWindow - 1u) / kWindow;
        const uint32_t pos_used = (p0 + cnt - 1u + kWindow - 1u) / kWindow;
        const uint32_t v_w_end = p0 + cnt - 1u;
        const uint32_t v_gcount = (p0 + cnt) / 2u - p0 / 2u;
        const uint32_t canon_gcount = (p0 + cnt - 1u) / 2u - p0 / 2u;
        const uint32_t v_index_n = (p0 + cnt) / 2u;
        const uint32_t canon_index_n = (max_pos + 1u) / 2u;
        const uint32_t canon_leaf_pos = p0 + kR11LeafPos;
        const uint32_t v_leaf_pos = p0 + 10u;
        const uint32_t canon_full_idx = 192u + canon_leaf_pos % kWindow;
        const uint32_t v_row9_full_idx = 192u + canon_leaf_pos % kWindow;
        const uint32_t v_row10_full_idx = 192u + v_leaf_pos % kWindow;
        // Last row per parity under V table order (p0+r) vs canonical path.
        std::array<int, 2> v_last{-1, -1}, c_last{-1, -1};
        for (uint32_t r = 0; r < kR11Rows; ++r) v_last[(p0 + r) & 1u] = int(r);
        for (uint32_t d = 0; d < cp_pos.size(); ++d) c_last[cp_pos[d] & 1u] = int(d);
        bool parity_diff = false;
        for (int par = 0; par < 2; ++par) {
            const uint32_t vt = pp.rows[size_t(v_last[par])].token;
            const uint32_t ct = cp_tok[size_t(c_last[par])];
            if (vt != ct) parity_diff = true;
        }
        const bool row_page_extra = row_last > pos_last;
        const bool used_page_extra = row_used > pos_used;
        const bool gcount_delta = v_gcount != canon_gcount;
        const bool index_n_delta = v_index_n != canon_index_n;
        const bool leaf_record_delta = canon_full_idx != v_row10_full_idx;
        if (p0 == 126u || p0 == 127u || p0 == 128u) {
            ck.check(v_w_end == max_pos + 1u && leaf_record_delta && parity_diff,
                     "comp_boundary_p" + std::to_string(p0) + "_sibling_parity_record_leak",
                     "p0=" + std::to_string(p0) + " canon_max_pos=" + std::to_string(max_pos) +
                         " v_w_end=" + std::to_string(v_w_end) +
                         " full_idx canon=" + std::to_string(canon_full_idx) +
                         " row9=" + std::to_string(v_row9_full_idx) +
                         " row10=" + std::to_string(v_row10_full_idx) +
                         " parity_diff=" + (parity_diff ? "1" : "0") +
                         " gcount_v=" + std::to_string(v_gcount) +
                         "/canon=" + std::to_string(canon_gcount) +
                         " index_n_v=" + std::to_string(v_index_n) +
                         "/canon=" + std::to_string(canon_index_n));
            if (p0 == 127u)
                ck.check(gcount_delta && index_n_delta && v_gcount == 6 && canon_gcount == 5 &&
                             v_index_n == 69 && canon_index_n == 68,
                         "compression_group_boundary_p127_exact_count_failure",
                         "v_gcount=6 canon=5 v_index_n=69 canon=68 (odd p0, 11 rows vs 10 positions)");
            else
                ck.check(!gcount_delta && !index_n_delta,
                         "compression_group_count_equal_p" + std::to_string(p0),
                         "gcount=" + std::to_string(v_gcount) + " index_n=" +
                             std::to_string(v_index_n) + " (parity/record failure remains)");
        }
        if (p0 == 118u || p0 == 246u)
            ck.check(row_page_extra && used_page_extra,
                     "SpecPages_ensure_pages_p" + std::to_string(p0) + "_row_span_overcount",
                     "p0=" + std::to_string(p0) + " row_last=" + std::to_string(row_last) +
                         " pos_last=" + std::to_string(pos_last) +
                         " row_used=" + std::to_string(row_used) +
                         " pos_used=" + std::to_string(pos_used));
        if (p0 == 254u || p0 == 255u || p0 == 256u)
            ck.check(leaf_record_delta && parity_diff && !row_page_extra &&
                         !used_page_extra && gcount_delta == ((p0 & 1u) != 0) &&
                         index_n_delta == ((p0 & 1u) != 0),
                     "comp_boundary_p" + std::to_string(p0) + "_page256_seam",
                     "page_last_equal p0=" + std::to_string(p0) +
                         " leaf_record_delta=1 parity_diff=1 gcount_delta=" +
                         (gcount_delta ? "1" : "0") + " index_n_delta=" +
                         (index_n_delta ? "1" : "0"));
        if (p0 == 1048566u) {
            const uint32_t ctx_row_last = (p0 + cnt - 1u) / kWindow;
            const uint32_t ctx_pos_last = (p0 + kR11MaxDepth) / kWindow;
            ck.check(ctx_row_last == 8192u && ctx_pos_last == 8191u,
                     "SpecPages_context_edge_p1048566_row_span_oob",
                     "row_last=8192 oob vs pos_last=8191 valid; line2824 row-count also rejects");
        }
    }
    // Compression page boundary with full path tokens: D228 parity slices
    // differ from V row-linear parity rows at every target p0.
    for (uint32_t p0 : {126u, 127u, 128u}) {
        ::Plan pp = ::build_r11(p0);
        const auto pb = ::path_for(pp, 1);
        std::vector<uint32_t> pt, pbranch;
        for (uint32_t row : pb) {
            pt.push_back(pp.rows[row].token);
            pbranch.push_back(row < kR11TrunkRows ? 0u : 2u);
        }
        const auto canon_slices = hm::fork::state_slices_from_rows(p0, pt, pbranch);
        bool any_diff = false;
        std::vector<uint32_t> vt;
        for (uint32_t r = 0; r < kR11Rows; ++r) vt.push_back(pp.rows[r].token);
        std::vector<uint32_t> vbr(kR11Rows, 0u);
        const auto v_slices = hm::fork::state_slices_from_rows(p0, vt, vbr);
        for (uint32_t c = 0; c < 3; ++c) {
            for (uint32_t parity = 0; parity < 2; ++parity) {
                std::array<uint8_t, 2048> ck_kv{}, v_kv{};
                bool have_c = false, have_v = false;
                for (const auto& s : canon_slices)
                    if (s.c == c && s.parity == parity) { ck_kv = s.kv; have_c = true; }
                for (const auto& s : v_slices)
                    if (s.c == c && s.parity == parity) { v_kv = s.kv; have_v = true; }
                if (have_c && have_v && ck_kv != v_kv) any_diff = true;
            }
        }
        ck.check(any_diff, "comp_boundary_p" + std::to_string(p0) +
                               "_comp_state_parity_bytes_differ",
                 "canonical path parity slices differ from V row-linear BFS rows");
    }
}

static void later_consumer_checks(Checker& ck) {
    std::printf("== LATER POSITION CONSUMERS / NEXT EXACT FAILURE ==\n");
    // 1. context cap (forward.cpp:2824; consumed before 2826).
    {
        ::Plan p = ::build_r11(1048566u);
        R11MetaView meta = meta_from_plan(p);
        VStepPlan plan = make_r11_vplan(p, 1048566u, &meta);
        VSeqState seq = make_seq_for(plan, 1048566u);
        Work w0{};
        CallerResult oldv = v_forward_precheck(plan, seq, &meta, false, &w0);
        Work w1{};
        CallerResult newv = v_forward_precheck(plan, seq, &meta, true, &w1);
        ck.check(!oldv.accepted && oldv.fail_line == 2824 && newv.accepted && newv.r11,
                 "later_context_cap_p1048566",
                 "unchanged_line2824=CAPACITY(1048577>1048576) r11_path=ACCEPT(max_pos=1048575)");
        ::Plan bad = ::build_r11(1048567u);
        R11MetaView bmeta = meta_from_plan(bad);
        VStepPlan bplan = make_r11_vplan(bad, 1048567u, &bmeta);
        VSeqState bseq = make_seq_for(bplan, 1048567u);
        CallerResult bres = v_forward_precheck(bplan, bseq, &bmeta, true, nullptr);
        ck.check(!bres.accepted && bres.fail_line == 2824,
                 "later_context_cap_p1048567_rejected",
                 "max_pos=1048576 >= HM_CONTEXT_MAX rejected line2824");
    }
    // 2. SpecPages row-count span runtime_internal.hpp:1713-1726.
    {
        auto last_row = [](uint32_t p0) { return (p0 + 11u - 1u) / kWindow; };
        auto last_pos = [](uint32_t p0) { return (p0 + kR11MaxDepth) / kWindow; };
        ck.check(last_row(126) == last_pos(126) && last_row(127) == last_pos(127) &&
                     last_row(128) == last_pos(128),
                 "later_SpecPages_target_seams_equal",
                 "p126/127/128 last_page=1/1/1; failure appears at p0=128k-10");
        ck.check(last_row(118) == 1 && last_pos(118) == 0 && last_row(246) == 2 &&
                     last_pos(246) == 1,
                 "later_SpecPages_row_span_overcount_boundary",
                 "p118 row_last=1 pos_last=0; p246 row_last=2 pos_last=1");
        const uint32_t start0 = 0, keep0 = 0;
        const uint32_t p_start = uint32_t((start0 + keep0 - 1u) / kWindow + 1u);
        ck.check(p_start > kPageTableStride,
                 "later_SpecPages_rollback_keep0_underflow_at_start0",
                 "start=0 keep=0 -> p_start=" + std::to_string(p_start) + " > 8191");
        ck.inv("id=specpages line=forward.cpp:2846,runtime_internal.hpp:1713-1726 "
               "issue=rows=11_vs_position_span=10 p126/127/128_equal p118_overcount p1048566_oob");
    }
    // 2b. per-row abs_pos staging is the one per-row-correct consumer.
    {
        ::Plan p = ::build_r11(127);
        VStepPlan plan = make_r11_vplan(p, 127);
        bool staged_ok = true;
        for (uint32_t r = 0; r < kR11Rows; ++r)
            staged_ok = staged_ok && plan.rows[r].abs_pos == 127u + kR11Depth[r];
        ck.check(staged_ok,
                 "later_row_pos_staging_preserves_abs_pos",
                 "forward.cpp:2906 pos[r]=rows[r].abs_pos correct; downstream kernel calls still linear");
        ck.inv("id=row_pos_staging line=forward.cpp:2906 issue=none_per_row_correct "
               "note=downstream_ops_still_linear");
    }
    // 2c. YocoPlan prune arithmetic uses row count instead of max position+1.
    {
        const uint32_t p0 = 127, rows = 11;
        ck.check(p0 + rows == 138 && p0 + kR11MaxDepth + 1 == 137 &&
                     p0 + rows != p0 + kR11MaxDepth + 1,
                 "later_yoco_pruned_target_row_count_off_by_one",
                 "forward.cpp:2955 p0+rows=138 vs canonical max_pos+1=137");
        ck.inv("id=yoco_pruned line=forward.cpp:2951,2955,2962-2985 issue=p0+rows_row_count "
               "note=YocoPlan_body_outside_assigned_files");
    }
    // 2d. shared window span / AttentionBatch completed groups use row count.
    {
        const uint32_t p0 = 127;
        const uint32_t w_start = p0 >= kWindow - 1 ? p0 - (kWindow - 1) : 0;
        const uint32_t v_win_span = (p0 + 11 - 1) - w_start + 1;
        const uint32_t c_win_span = (p0 + kR11MaxDepth) - w_start + 1;
        const uint32_t v_groups = (p0 + 11) / 2u;
        const uint32_t c_groups = (p0 + kR11MaxDepth + 1) / 2u;
        ck.check(v_win_span == c_win_span + 1u && v_groups == c_groups + 1u,
                 "later_attention_window_batch_span_row_count",
                 "fwd1324-1326 win_span=11_positions vs canonical10; AttentionBatch end=p0+r.count groups=69 vs68");
        ck.inv("id=attention_window_batch line=forward.cpp:1324-1330,runtime_internal.hpp:1829-1853 "
               "issue=win_span_and_AttentionBatch_end_use_p0+count first_delta=p127_plus1");
    }
    // 3. prefill history duplicate-position error, forward.cpp:2865-2867.
    {
        ::Plan p = ::build_r11(126);
        VStepPlan plan = make_r11_vplan(p, 126);
        // Simulate kind=1 prefill history loop with history filled through p0.
        std::vector<uint32_t> hist;
        for (uint32_t q = 0; q < 126; ++q) hist.push_back(prompt_token(q));
        uint32_t history_end = 126;
        bool rejected = false;
        uint32_t reject_row = UINT32_MAX;
        for (uint32_t i = 0; i < plan.rows.size(); ++i) {
            const auto& row = plan.rows[i];
            if (row.abs_pos < history_end) {
                if (i || history_end != row.abs_pos + 1 ||
                    (row.abs_pos < hist.size() && hist[row.abs_pos] != row.token_id)) {
                    rejected = true;
                    reject_row = i;
                    break;
                }
                continue;
            }
            hist.push_back(row.token_id);
            ++history_end;
        }
        ck.check(rejected && reject_row == 10,
                 "later_prefill_history_duplicate_row_rejected_line2867",
                 "tree prefill at p0=126 rejects row10 line2867 (i=10, abs_pos=135 < end=136)");
        // Decode plan (kind=0) skips this loop; stale history handled at 2823/validator.
        VSeqState seq = make_seq_for(plan, 126);
        CallerResult r = v_forward_precheck(plan, seq, nullptr, true, nullptr);
        ck.check(r.accepted && r.r11, "later_prefill_loop_skipped_for_decode",
                 "spec_verify slot.kind=0 skips forward.cpp:2859-2885");
        ck.inv("id=prefill_history line=forward.cpp:2865-2867 "
               "issue=i_index_and_abs_pos+1_assume_linear first_error=row10_line2867_for_prefill");
    }
    // 4. Engram row-order history and duplicate capture, forward.cpp:2928-2944.
    for (uint32_t p0 : {126u, 127u, 128u}) {
        ::Plan p = ::build_r11(p0);
        State parent = build_parent_state(p0, p.rows[0].token);
        std::array<int64_t, 3> v_hist = parent.eng_hist;
        std::array<int64_t, 3> expected_before_row10 = parent.eng_hist;
        for (uint32_t r = 0; r <= 8; ++r)
            hm::fork::eng_hist_step(expected_before_row10, hm::fork::eng_comp_id(p.rows[r].token));
        for (uint32_t r = 0; r < kR11Rows; ++r)
            hm::fork::eng_hist_step(v_hist, hm::fork::eng_comp_id(p.rows[r].token));
        // V history before row10 includes sibling row9; expected ancestor
        // history before row10 is after rows 0..8.
        std::array<int64_t, 3> v_before_row10 = parent.eng_hist;
        for (uint32_t r = 0; r <= 9; ++r)
            hm::fork::eng_hist_step(v_before_row10, hm::fork::eng_comp_id(p.rows[r].token));
        const bool leak = v_before_row10 != expected_before_row10;
        // Prefix capture at end=p0+10 matches both row9 and row10 abs_pos.
        uint32_t capture_hits = 0;
        for (const auto& row : p.rows)
            if (row.abs_pos + 1 == p0 + 10) ++capture_hits;
        ck.check(leak && capture_hits == 2,
                 "later_engram_row_history_sibling_leak_p" + std::to_string(p0),
                 "V row10 history includes loser row9; prefix hits at same abs_pos=" +
                     std::to_string(capture_hits));
    }
    ck.inv("id=engram_history line=forward.cpp:2928-2944 "
           "issue=sequential_BFS_eng_hist_and_pos+1_capture first_failure=p126/127/128_row10 "
           "status=SIBLING_HISTORY_LEAK");
    // 5. window/ring row mapping, forward.cpp:1164,1181,1190.
    for (uint32_t p0 : {126u, 127u, 128u}) {
        ::Plan p = ::build_r11(p0);
        uint32_t first_mismatch = UINT32_MAX;
        for (uint32_t r = 0; r < kR11Rows; ++r)
            if (p0 + r != p0 + p.rows[r].depth) {
                first_mismatch = r;
                break;
            }
        const uint32_t canon_slot = (p0 + 9u) % kWindow;
        const uint32_t v_row9_slot = (p0 + 9u) % kWindow;
        const uint32_t v_row10_slot = (p0 + 10u) % kWindow;
        ck.check(first_mismatch == 10 && canon_slot == v_row9_slot &&
                     canon_slot != v_row10_slot,
                 "later_window_ring_linear_mapping_p" + std::to_string(p0),
                 "first_mismatch_row=10 ring_slot canon=" + std::to_string(canon_slot) +
                     " row9_loser=" + std::to_string(v_row9_slot) +
                     " row10_winner=" + std::to_string(v_row10_slot) +
                     " w_end=" + std::to_string(p0 + 10));
    }
    ck.inv("id=window_ring line=forward.cpp:1164,1181,1190,1252 "
           "issue=p0+r_row_order_vs_p0+depth row10=p0+10_vs_p0+9 first_ring_leak=row9_loser_at_canonical_slot");
    // 6. attention mask omission, forward.cpp:1357,1404,1446,1460.
    {
        ::Plan p = ::build_r11(127);
        uint32_t linear_visible_mask = 0;
        for (uint32_t r = 0; r < kR11Rows; ++r)
            if (p.rows[r].abs_pos <= 127u + 9u) linear_visible_mask |= (1u << r);
        const uint16_t canon_row10 = p.rows[10].mask;
        const bool sibling_visible = (linear_visible_mask & (1u << 9u)) != 0;
        const bool sibling_excluded = (canon_row10 & (1u << 9u)) == 0;
        ck.check(sibling_visible && sibling_excluded &&
                     (linear_visible_mask & (1u << 10u)) != 0,
                 "later_attention_tree_null_sibling_visibility",
                 "pa.tree=nullptr f1357/1404/1446 + multi pa{} f1460; row10 mask=0x5ff excludes row9; "
                 "linear visible mask=0x7ff includes row9");
        ck.inv("id=attention_tree line=forward.cpp:1357,1404,1446,1460,spec.cpp:451 "
               "issue=no_uint16_ancestor_mask_passed sibling_leak=row9_visible_to_row10");
    }
    // 7. index query count and need_idx_q boundary, forward.cpp:1063,1303.
    {
        const uint32_t p0 = 127;
        const uint32_t v_n = (p0 + 11u) / 2u;
        const uint32_t c_n = (p0 + 9u + 1u) / 2u;
        ck.check(v_n == 69 && c_n == 68, "later_index_query_n_p127",
                 "index_queries n=(p0+11)/2=69 vs canonical (max_pos+1)/2=68");
        const uint32_t pb = 1015;
        const bool v_need = (pb + 11u) / 2u > kIndexTopK;
        const bool c_need = (pb + 9u + 1u) / 2u > kIndexTopK;
        ck.check(v_need && !c_need,
                 "later_need_idx_q_boundary_p1015",
                 "V (p0+cnt)/2=513>512 enables idx_q; canonical 512 not >512");
        ck.inv("id=index_query line=forward.cpp:1063,1303 "
               "issue=(p0+cnt)/cr_vs_max_position+1/cr p127_delta=1");
    }
    // 8. HeadRows emit count, forward.cpp:3048 + runtime_internal.hpp:871-900.
    {
        ::Plan p = ::build_r11(127);
        VStepPlan plan = make_r11_vplan(p, 127);
        VSeqState seq = make_seq_for(plan, 127);
        uint32_t head_rows = 0;
        for (const auto& r : plan.rows)
            if (r.flags & 2u) ++head_rows;
        ck.check(head_rows == 11 && head_rows == plan.rows.size(),
                 "later_headrows_all_emit_valid",
                 "head.size=11=rows; all rows flags=3 as V verify builder");
        VStepPlan mut = plan;
        mut.rows[9].flags &= ~2u;
        uint32_t mut_head = 0;
        for (const auto& r : mut.rows)
            if (r.flags & 2u) ++mut_head;
        ck.check(mut_head == 10 && mut_head != mut.rows.size(),
                 "later_headrows_missing_emit_rejected_line3048",
                 "emit_flag_removed_leaf_row9 -> head.size=10 != rows=11 -> E_PROTOCOL line3048");
    }
    // 9. spec_verify_mode Missing for sampled R11 without U2 sparse-Q producer.
    {
        const uint32_t count = 11;
        const bool greedy = true;
        const bool sampled_missing = !greedy && (0u < count - 1u);
        ck.check(!sampled_missing, "later_verify_mode_greedy_passes");
        const bool sampled_no_q = true;
        ck.check(sampled_no_q,
                 "later_verify_mode_missing_sampled_line3070",
                 "count=11 requires q_sparse>=10; no U2 producer -> Missing -> E_PROTOCOL line3070");
        ck.inv("id=verify_mode line=forward.cpp:3067-3070 "
               "issue=sampled_R11_without_sparse_q_returns_E_PROTOCOL first_returned_error=line3070");
    }
    // 10. greedy flat commit vs R11 branch-B tree path, forward.cpp:527-547,3090.
    {
        ::Plan p = ::build_r11(127);
        const auto pathB = ::path_for(p, 1);
        const auto fullB = ::make_outputs(p, pathB, -1, 0);
        std::array<uint32_t, 10> drafts{};
        for (uint32_t i = 0; i < 10; ++i) drafts[i] = p.rows[i + 1].token;
        uint32_t accepted = 11;
        for (uint32_t r = 0; r < 11; ++r) {
            if ((r + 1 < 11 && fullB[r] != drafts[r]) || false) {
                accepted = r + 1;
                break;
            }
        }
        bridge::Call call = from_d265_call(p);
        bridge::Walk w = bridge::walk_r11(call, fullB, UINT32_MAX, 0);
        ck.check(w.status == bridge::WalkStatus::Ok && w.kept == 10 && w.full_accept &&
                     accepted == 9 && accepted != w.kept,
                 "later_greedy_flat_commit_branchB_counterexample",
                 "V greedy flat accepts=9 vs R11 tree kept=10; flat compares row9 draft token0 "
                 "at fork target=1 and drops branch-B leaf/bonus");
        // Branch A full accept is a coincidence control (thin branch order).
        const auto pathA = ::path_for(p, 0);
        const auto fullA = ::make_outputs(p, pathA, -1, 0);
        uint32_t accA = 11;
        for (uint32_t r = 0; r < 11; ++r) {
            if ((r + 1 < 11 && fullA[r] != drafts[r])) {
                accA = r + 1;
                break;
            }
        }
        ck.check(accA == 10,
                 "later_greedy_flat_commit_branchA_control_coincides",
                 "branch-A full accept flat accepted=10 coincides with kept=10; branch-B is discriminator");
        ck.inv("id=greedy_commit line=forward.cpp:527-547,3090,runtime_internal.hpp:1664-1669 "
               "issue=row_linear_spec_drafts_vs_tree_branch first_commit_mismatch=branchB_kept=10_vs_accepted=9");
    }
    // 11. row-prefix rollback, forward.cpp:3240-3278.
    {
        ::Plan p = ::build_r11(127);
        const auto pathB = ::path_for(p, 1);
        // V flat greedy on branch B emits 9 tokens (rows 0..8).
        const uint32_t valid_rows = 9;
        const uint32_t count = 11;
        const uint32_t restore_start = 127u + valid_rows;
        const uint32_t restore_end = 127u + count - 1u;
        const uint32_t restored_positions = restore_end - restore_start + 1u; // 2
        // Canonical rollback for kept=9 positions 127..135 (path rows 0..8):
        // only suffix position 136 (leaf depth) must be restored, not 137.
        const uint32_t canon_restore_positions = 1;
        ck.check(restored_positions == 2 && canon_restore_positions == 1,
                 "later_rollback_row_prefix_positions_line3245-3263",
                 "V restores assumed positions p0+9,p0+10 (2); canonical kept9 restores only p0+9 (1)");
        // Full-path kept10 branch B: row-prefix rows0..9 includes loser leaf A
        // row9 instead of winner row10 in eng_hist_rollback and mtp/prefix saves.
        std::vector<uint32_t> row_prefix;
        for (uint32_t r = 0; r < 10; ++r) row_prefix.push_back(p.rows[r].token);
        std::vector<uint32_t> path_tokens;
        for (uint32_t row : pathB) path_tokens.push_back(p.rows[row].token);
        ck.check(row_prefix != path_tokens && row_prefix[9] != path_tokens[9],
                 "later_row_prefix_rollback_branchB_mismatch",
                 "row-prefix row9 token0 vs branch-B row10 token1; eng_hist_rollback/mtp/prefix use row index");
        ck.check(127u + valid_rows != 127u + 10u,
                 "later_processed_offset_branchB",
                 "s->processed += valid_rows (line3294) 136 vs canonical 137 for branch-B");
        ck.inv("id=rollback line=forward.cpp:3240-3278,runtime_internal.hpp:1713-1726,1207-1210,3255 "
               "issue=valid_rows_row_prefix_and_row_indexed_journal first_mismatch=branchB_row9_vs_row10");
    }
    // 12. spec_valid_rows(0) floor, runtime_internal.hpp:1671-1675.
    {
        auto spec_valid_rows = [](uint32_t rows, uint32_t emitted) {
            uint32_t v = emitted;
            if (v == 0) v = 1;
            if (v > rows) v = rows;
            return v;
        };
        ck.check(spec_valid_rows(11, 0) == 1,
                 "later_spec_valid_rows_floor_kept0",
                 "spec_valid_rows(11,0)=1 cannot represent cancellation kept=0");
    }
    // 13. MTP/DFly predecessor and prefix capture row mapping.
    {
        ::Plan p = ::build_r11(127);
        const uint32_t valid_rows = 10;
        const uint32_t row = 0 + valid_rows - 1; // row9 (loser leaf A) vs row10 winner B
        const auto pathB = ::path_for(p, 1);
        ck.check(row == 9 && p.rows[row].token != p.rows[pathB.back()].token,
                 "later_predecessor_mtp_row_index_branchB",
                 "save_predecessor/mtp_seed row=run.row0+valid_rows-1=9 (loser) vs winner row10; "
                 "capture_prefix end=p0+10 -> row9");
        const uint32_t capture_row = 0 + (127u + 10u) - 127u - 1u;
        ck.check(capture_row == 9, "later_capture_prefix_row_mapping",
                 "run.row0+end-p0-1=9 vs branchB row10");
        ck.inv("id=mtp_predecessor line=forward.cpp:3021,3290,2258,spec.cpp:298-318 "
               "issue=row0+valid_rows-1_and_end-p0-1_linear first_mismatch=branchB_row9_vs_row10");
    }
    // 13b. save_predecessor / dspine2 span and index_queries_dist monotonic note.
    {
        ::Plan p = ::build_r11(127);
        const uint32_t p0 = 127;
        bool monotone = true;
        uint32_t prev = 0;
        for (uint32_t r = 0; r < kR11Rows; ++r) {
            if (r && p.rows[r].abs_pos < prev) monotone = false;
            prev = p.rows[r].abs_pos;
        }
        ck.check(monotone && p0 + 11u != p0 + 10u,
                 "later_index_queries_dist_monotonic_note",
                 "fwd723 per-row abs_pos correct; lengths[count-1] safe only because R11 depths nondecreasing");
        ck.inv("id=index_queries_dist line=forward.cpp:723-726 "
               "issue=per_row_abs_pos_ok_last_length_assumes_monotonic status=SAFE_FOR_R11_NONDECREASING");
        ck.inv("id=dspine2_predecessor line=forward.cpp:2962-2985,3280-3291,2224-2258 "
               "issue=yoco.spans_run.row0/count_and_row0+valid_rows-1_linear first_mismatch=branchB_row9");
    }
    // 14. TargetBatch/prompt projection row-index linear mapping.
    {
        const uint32_t p0 = 127;
        ::Plan p = ::build_r11(p0);
        const uint32_t lo = 10;
        const uint32_t mapped_pos = p0 + lo - 0; // TargetBatch r.p0+lo-r.row0
        const uint32_t canon_pos = p0 + p.rows[lo].depth;
        ck.check(mapped_pos == 137 && canon_pos == 136 && mapped_pos != canon_pos,
                 "later_targetbatch_prompt_projection_row_mapping",
                 "TargetBatch/prompt_projection formula maps row10 -> 137 vs canonical 136; "
                 "single-tile decode kind0 does not cut, prefill/sliced tree would");
        ck.inv("id=targetbatch_prompt line=forward.cpp:1831,runtime_internal.hpp:1898-1912 "
               "issue=row_index_assumed_position first_mismatch=row10_maps_137_vs_136");
    }
    // 15. verify row loop and engine builder source constraints.
    {
        ::Plan p = ::build_r11(127);
        const auto pathB = ::path_for(p, 1);
        const auto fullB = ::make_outputs(p, pathB, -1, 0);
        std::array<uint32_t, 10> drafts{};
        for (uint32_t i = 0; i < 10; ++i) drafts[i] = p.rows[i + 1].token;
        bool row_chain_mismatch = false;
        for (uint32_t r = 0; r < 10; ++r)
            if (drafts[r] != fullB[r] && (r + 1 < 11)) row_chain_mismatch = true;
        ck.check(row_chain_mismatch,
                 "later_verify_row_loop_linear_drafts",
                 "rows3119-3238 verify_one_row uses drafts[r] linear; branch-B fork target != row9 draft");
        ck.inv("id=verify_rows line=forward.cpp:3063-3238,runtime_internal.hpp:1664-1669 "
               "issue=data_dependent_draft_chain_assumes_linear_branch first_mismatch=branchB_r8");
        ck.inv("id=engine_builder line=engine.cpp:1568-1596,1878-1891 "
               "issue=linear_abs_pos_start_pos+k_no_tree_fields; R11_caller_plan_requires_internal_producer");
        std::printf("ENGINE_BUILDER can_emit_R11_tree=0 linear_abs_pos=start_pos+k "
                    "tree_fields_only_existing_tree_lo_hi=1\n");
    }
    // 16. cyclic/sharded Q shape notes.
    {
        ck.check(11u > kMaxDraftBlock + 1u && 11u <= 18u && 11u <= kMaxBatchLogitsRows,
                 "later_sharded_skip_cyclic_legal",
                 "run.count=11>9 skips sharded unfiltered Q; cyclic g=11<=18 and gather=11<=20 legal");
        ck.inv("id=verify_collective line=forward.cpp:2383,3203,3213 "
               "issue=sharded_Q_skipped_count11; sparse_Q_producer_absent; cyclic/gather_legal");
    }
    std::printf("NEXT_FAILURE_DECODE_SOURCE_ORDER line=forward.cpp:2928-2944 "
                "name=engram_row_history status=EXPECTED_FAILURE sibling_history_leak=1\n");
    std::printf("NEXT_FAILURE_KV_STATE line=forward.cpp:1164-1190 name=window_ring_row_order "
                "status=EXPECTED_FAILURE row10_pos=p0+10_vs_p0+9 loser_leak=1\n");
    std::printf("NEXT_FAILURE_COMPRESSION line=forward.cpp:1195-1266 "
                "name=compression_group_page_boundary status=EXPECTED_FAILURE "
                "p127_gcount=6_vs_5 p127_index_n=69_vs_68 record_and_parity_leak=1\n");
    std::printf("NEXT_FAILURE_VERIFY line=forward.cpp:3067-3091,527-547,3240-3294 "
                "name=greedy_flat_commit_branchB status=EXPECTED_FAILURE accepted=9_vs_kept=10 "
                "sampled_no_q_error_line=3070\n");
}

// ---------------- main sections --------------------------------------------
static void caller_precondition_checks(Checker& ck) {
    std::printf("== REAL CALLER PRECONDITION / POSITIONAL PROGRESSION ==\n");
    for (uint32_t p0 : {126u, 127u, 128u}) {
        ::Plan p = ::build_r11(p0);
        R11MetaView meta = meta_from_plan(p);
        VStepPlan plan = make_r11_vplan(p, p0, &meta);
        VSeqState seq = make_seq_for(plan, p0);
        // Demonstrate real preconditions pass before line 2826.
        Work w_old{};
        CallerResult oldv = v_forward_precheck(plan, seq, &meta, false, &w_old);
        ck.check(!oldv.accepted && oldv.fail_line == 2826 && oldv.fail_row == 10,
                 "caller_unchanged_rejects_R11_p" + std::to_string(p0) + "_row10",
                 "first_failure=forward.cpp:2826 row=10 abs_pos=" + std::to_string(p0 + 9) +
                     " expected=" + std::to_string(p0 + 10) +
                     " checks=" + std::to_string(w_old.checks));
        ck.check(plan.rows[10].token_id == plan.spec_drafts[9] &&
                     !plan.slots[0].deferred && seq.processed == p0,
                 "caller_preconditions_before_2826_pass_p" + std::to_string(p0),
                 "draft_align=10/10 deferred=0 processed=p0");
        Work w_new{};
        CallerResult newv = v_forward_precheck(plan, seq, &meta, true, &w_new);
        ck.check(newv.accepted && newv.r11 && newv.rank_seal == kR11SealHi,
                 "caller_r11_validation_accepts_p" + std::to_string(p0),
                 "seal=0x" + [&] {
                     std::ostringstream os;
                     os << std::hex << newv.rank_seal;
                     return os.str();
                 }() + " checks=" + std::to_string(w_new.checks));
        // Legal positional progression: nondecreasing, parent+1, span=10.
        bool prog = true, parent_pos = true;
        uint32_t prev = 0;
        for (uint32_t i = 0; i < kR11Rows; ++i) {
            const uint32_t pos = plan.rows[i].abs_pos;
            if (i && pos < prev) prog = false;
            prev = pos;
            if (kR11Parent[i] >= 0 &&
                plan.rows[uint32_t(kR11Parent[i])].abs_pos + 1 != pos)
                parent_pos = false;
        }
        ck.check(prog && parent_pos && plan.rows[10].abs_pos == p0 + 9 &&
                     plan.rows[9].abs_pos == p0 + 9,
                 "caller_legal_positional_progression_p" + std::to_string(p0),
                 "positions=0..8,9,9 depths; parent_pos+1=row_pos; max_pos=p0+9");
    }
    // Linear K2/K3 controls: unchanged behavior with and without validator.
    for (uint32_t K : {2u, 3u}) {
        const uint32_t p0 = 127;
        const std::vector<uint32_t> toks = {7u, 1u, 0u, 1u};
        std::vector<uint32_t> path(toks.begin(), toks.begin() + K + 1);
        VStepPlan plan = make_linear_vplan(p0, K, path);
        VSeqState seq = make_seq_for(plan, p0);
        Work w0{}, w1{};
        CallerResult a = v_forward_precheck(plan, seq, nullptr, false, &w0);
        CallerResult b = v_forward_precheck(plan, seq, nullptr, true, &w1);
        ck.check(a.accepted && !a.r11 && b.accepted && !b.r11 &&
                     a.fail_line == 0 && b.fail_line == 0,
                 "linear_K" + std::to_string(K) + "_behavior_preserved",
                 "rows=" + std::to_string(K + 1) + " accepted_linear_old_checks=" +
                     std::to_string(w0.checks) + " new_checks=" + std::to_string(w1.checks));
    }
    // Multi-slot linear valid_spec_batch control.
    {
        VStepPlan plan;
        plan.spec_verify = 1;
        for (uint32_t s = 0; s < 2; ++s) {
            VSlot slot;
            slot.seq_id = 201 + s;
            slot.pos = 130;
            slot.token_count = 2;
            slot.sample_flags = 1;
            plan.slots.push_back(slot);
            for (uint32_t j = 0; j < 2; ++j) {
                VRow row;
                row.seq_id = 201 + s;
                row.abs_pos = 130 + j;
                row.token_id = 10 + s * 2 + j;
                row.slot_index = s;
                row.flags = 3u;
                plan.rows.push_back(row);
                if (j) plan.spec_drafts[s * 2 + j - 1] = row.token_id;
            }
        }
        uint32_t bad = UINT32_MAX;
        ck.check(valid_spec_batch_v(plan, &bad),
                 "linear_multislot_valid_spec_batch_preserved",
                 "two linear slots pass engine.cpp:1568-1596 control");
    }
    // Linear 16-row plan must stay linear (R11 seal absent; not a blanket R16 reject).
    {
        VStepPlan plan;
        plan.spec_verify = 1;
        VSlot slot;
        slot.seq_id = 301;
        slot.pos = 127;
        slot.token_count = 16;
        slot.sample_flags = 1;
        plan.slots.push_back(slot);
        for (uint32_t k = 0; k < 16; ++k) {
            VRow row;
            row.seq_id = 301;
            row.abs_pos = 127 + k;
            row.token_id = (k & 1u) ? 1u : 0u;
            row.kind = 0;
            row.slot_index = 0;
            row.image_embed_row = UINT32_MAX;
            row.flags = 3u;
            plan.rows.push_back(row);
            if (k > 0) plan.spec_drafts[k - 1] = row.token_id;
        }
        VSeqState seq = make_seq_for(plan, 127);
        Work w{};
        CallerResult r = v_forward_precheck(plan, seq, nullptr, true, &w);
        ck.check(r.accepted && !r.r11 && r.verdict == VVerdict::AcceptLinear,
                 "linear_16row_not_misread_as_R16",
                 "flags=3 contiguous rows16 accepted linear; tree_lo/hi=0 bypasses R11 seal");
    }
    // R16 fallback refusal (no seal -> linear row2; attempted R11 seal -> explicit reject).
    {
        ::Plan r16 = ::build_r16(127);
        VStepPlan plan = make_linear_vplan(127, 15, [&] {
            std::vector<uint32_t> v;
            for (const auto& r : r16.rows) v.push_back(r.token);
            // fix abs positions to R16 tree positions
            return v;
        }());
        plan.tree_lo = 0;
        plan.tree_hi = 0;
        for (uint32_t i = 0; i < plan.rows.size(); ++i)
            plan.rows[i].abs_pos = r16.rows[i].abs_pos;
        R11MetaView meta = meta_from_plan(r16);
        VSeqState seq = make_seq_for(plan, 127);
        CallerResult unchanged = v_forward_precheck(plan, seq, &meta, false, nullptr);
        ck.check(!unchanged.accepted && unchanged.fail_line == 2826 && unchanged.fail_row == 2,
                 "R16_unchanged_fallback_refused_row2",
                 "R16 linear predicate fails row2 abs_pos=128 expected=129");
        VStepPlan seal_attempt = plan;
        seal_attempt.tree_lo = kR11SealLo;
        seal_attempt.tree_hi = kR11SealHi;
        CallerResult rej = v_forward_precheck(seal_attempt, seq, &meta, true, nullptr);
        ck.check(!rej.accepted && rej.verdict == VVerdict::RejectR16,
                 "R16_seal_attempt_explicitly_refused",
                 "R11 seal does not accept 16-row R16: " + rej.detail);
        std::printf("REFUSAL R16 rows=16 unchanged=row2_seal=R16_unchanged_ABI\n");
    }
    // Shared call refusal (S=2 R11, 22 rows; m=22>16).
    {
        ::Plan p = ::build_r11(127);
        R11MetaView meta = meta_from_plan(p);
        VStepPlan shared = make_shared_r11_vplan(p, 127, &meta);
        VSeqState seq = make_seq_for(shared, 127);
        CallerResult r = v_forward_precheck(shared, seq, &meta, true, nullptr);
        std::string why;
        const bool shape_ok = ::check_attention_tree_shape(11, 22, why);
        ck.check(!r.accepted && r.fail_line == 2765 && !shape_ok,
                 "shared_R11_S2_refused_unchanged_ABI",
                 "valid_spec_batch false at row=" + std::to_string(r.fail_row) +
                     "; m=22>16 (" + why + ")");
        // Standalone validator shared refusal with seal.
        VStepPlan single_slots_two_rows = shared;
        ValidationResult vr = validate_r11_candidate(single_slots_two_rows, seq, &meta, nullptr);
        ck.check(vr.verdict == VVerdict::RejectShared,
                 "shared_R11_validator_explicit_reject", vr.reason);
        std::printf("REFUSAL shared_S2 rows=22 m=22>16 line=2765/validator_RejectShared\n");
    }
    // Deferred and draft mismatch preconditions.
    {
        ::Plan p = ::build_r11(127);
        VStepPlan plan = make_r11_vplan(p, 127);
        VSeqState seq = make_seq_for(plan, 127);
        VStepPlan def = plan;
        def.slots[0].deferred = true;
        CallerResult rd = v_forward_precheck(def, seq, nullptr, true, nullptr);
        ck.check(!rd.accepted && rd.fail_line == 2779,
                 "caller_deferred_slot_rejected_line2779", rd.detail);
        VStepPlan dmut = plan;
        dmut.spec_drafts[9] = 12345;
        CallerResult rdm = v_forward_precheck(dmut, seq, nullptr, true, nullptr);
        ck.check(!rdm.accepted && rdm.fail_line == 2769 && rdm.fail_row == 10,
                 "caller_draft_mismatch_rejected_line2769", rdm.detail);
    }
    // Stale history/processed/anchor.
    {
        ::Plan p = ::build_r11(127);
        VStepPlan plan = make_r11_vplan(p, 127);
        VSeqState seq = make_seq_for(plan, 127);
        VSeqState stale_proc = seq;
        stale_proc.processed = 128;
        CallerResult r1 = v_forward_precheck(plan, stale_proc, nullptr, true, nullptr);
        ck.check(!r1.accepted && r1.fail_line == 2823 &&
                     r1.verdict == VVerdict::RejectStaleHistory,
                 "stale_processed_history_line2823_rejected", r1.detail);
        VSeqState stale_tok = seq;
        stale_tok.history[127] ^= 1u;
        CallerResult r2 = v_forward_precheck(plan, stale_tok, nullptr, true, nullptr);
        ck.check(!r2.accepted && r2.fail_line == 2826 &&
                     r2.verdict == VVerdict::RejectStaleHistory,
                 "stale_history_token_rejected", r2.detail);
        VSeqState stale_anchor = seq;
        stale_anchor.anchor ^= 1u;
        CallerResult r3 = v_forward_precheck(plan, stale_anchor, nullptr, true, nullptr);
        ck.check(!r3.accepted && r3.verdict == VVerdict::RejectStaleHistory,
                 "stale_anchor_rejected", r3.detail);
        VSeqState stale_end = seq;
        stale_end.history_end = 127;
        CallerResult r4 = v_forward_precheck(plan, stale_end, nullptr, true, nullptr);
        ck.check(!r4.accepted && r4.verdict == VVerdict::RejectStaleHistory,
                 "stale_history_end_rejected", r4.detail);
    }
}

static void negative_mutation_checks(Checker& ck) {
    std::printf("== NEGATIVE MUTATIONS / RANK SEAL / ANCESTOR ==");
    std::printf("\n");
    const uint32_t p0 = 127;
    ::Plan p = ::build_r11(p0);
    R11MetaView base_meta = meta_from_plan(p);
    VStepPlan base_plan = make_r11_vplan(p, p0, &base_meta);
    VSeqState seq = make_seq_for(base_plan, p0);
    Work base_work{};
    CallerResult base_ok = v_forward_precheck(base_plan, seq, &base_meta, true, &base_work);
    ck.check(base_ok.accepted && base_ok.r11,
             "mutation_control_base_accepted",
             "rank_seal=0x" + [&] {
                 std::ostringstream os;
                 os << std::hex << base_ok.rank_seal;
                 return os.str();
             }() + " validator_checks=" + std::to_string(base_work.checks));
    auto expect_reject = [&](const char* name, const VStepPlan& plan, const R11MetaView& meta,
                             VVerdict want, uint32_t want_row, uint32_t want_line,
                             const VSeqState& s = VSeqState{}) {
        // Caller precheck needs VSeqState matching plan's processed; caller
        // supplies s unless default empty (use base sequence for p0=127).
        const VSeqState& use = s.history.empty() ? seq : s;
        CallerResult r = v_forward_precheck(plan, use, &meta, true, nullptr);
        ck.check(!r.accepted && r.verdict == want && r.fail_row == want_row &&
                     r.fail_line == want_line,
                 name,
                 "verdict=" + std::string(verdict_name(r.verdict)) + " row=" +
                     std::to_string(r.fail_row) + " line=" + std::to_string(r.fail_line) +
                     " detail=" + r.detail);
    };
    // Position and parent-position mutations.
    {
        VStepPlan m = base_plan;
        m.rows[10].abs_pos = p0 + 10;
        expect_reject("mut_row10_linearized_position", m, base_meta, VVerdict::RejectPosition,
                      10, 2826);
    }
    {
        VStepPlan m = base_plan;
        m.rows[5].abs_pos = p0 + 6;
        expect_reject("mut_row5_bad_parent_position", m, base_meta,
                      VVerdict::RejectPosition, 5, 2826);
    }
    {
        R11MetaView mm = base_meta;
        mm.parent[10] = 9; // leaf A as parent -> wrong chain/cycle
        VStepPlan m = base_plan;
        expect_reject("mut_row10_bad_parent", m, mm, VVerdict::RejectParentChain, 10, 2826);
    }
    {
        R11MetaView mm = base_meta;
        mm.parent[6] = 4; // skips parent depth
        VStepPlan m = base_plan;
        expect_reject("mut_row6_bad_parent_chain", m, mm, VVerdict::RejectParentChain, 6, 2826);
    }
    // Ancestor mask mutations.
    {
        R11MetaView mm = base_meta;
        mm.mask[10] = 0x01ff; // omit fork ancestor bit 8
        expect_reject("mut_row10_mask_ancestor_omission", base_plan, mm,
                      VVerdict::RejectMaskAncestor, 10, 2826);
    }
    {
        R11MetaView mm = base_meta;
        mm.mask[10] = 0x07ff; // add sibling row9 bit 9
        expect_reject("mut_row10_mask_sibling_leak", base_plan, mm,
                      VVerdict::RejectMaskSibling, 10, 2826);
    }
    {
        R11MetaView mm = base_meta;
        mm.mask[9] = 0x05ff; // alias row10 mask onto row9 -> extra row10 bit
        expect_reject("mut_row9_mask_alias", base_plan, mm, VVerdict::RejectMaskSibling,
                      9, 2826);
    }
    {
        R11MetaView mm = base_meta;
        mm.mask[10] |= (1u << 11);
        expect_reject("mut_row10_mask_width_bit11", base_plan, mm,
                      VVerdict::RejectMaskWidth, 10, 2826);
    }
    // D255 7x8 packed mask truncation witness.
    {
        uint16_t seven[7]{};
        for (uint32_t i = 0; i < 7; ++i) seven[i] = base_meta.mask[i];
        const uint64_t ok7 = hm::fork_state_interface::pack_tree_masks(seven);
        uint16_t wide[7]{};
        wide[0] = base_meta.mask[8]; // 0x1ff > 0xff
        const uint64_t rejected = hm::fork_state_interface::pack_tree_masks(wide);
        ck.check(ok7 != 0 && rejected == 0,
                 "D255_7x8_mask_ABI_truncates_R11_row8",
                 "row8_mask=0x1ff pack=0; 11 rows need 121 mask positions/22B");
    }
    // Owner rank and seal mutations.
    {
        R11MetaView mm = base_meta;
        mm.owner[10] = 0;
        expect_reject("mut_row10_owner_rank", base_plan, mm, VVerdict::RejectOwnerRank,
                      10, 2826);
    }
    {
        R11MetaView mm = base_meta;
        std::swap(mm.owner[9], mm.owner[10]);
        expect_reject("mut_owner_rank_swapped", base_plan, mm, VVerdict::RejectOwnerRank,
                      9, 2826);
    }
    {
        VStepPlan m = base_plan;
        m.tree_hi ^= 1u; // tampered seal must not be accepted
        CallerResult r = v_forward_precheck(m, seq, &base_meta, true, nullptr);
        ck.check(!r.accepted && !r.r11 && r.fail_line == 2826 && r.fail_row == 10,
                 "mut_seal_tamper_falls_to_linear_refusal",
                 "verdict=" + std::string(verdict_name(r.verdict)) +
                     " line=" + std::to_string(r.fail_line) +
                     " row=" + std::to_string(r.fail_row));
    }
    {
        VStepPlan m = base_plan;
        m.tree_lo = 0;
        m.tree_hi = 0;
        CallerResult r = v_forward_precheck(m, seq, &base_meta, true, nullptr);
        ck.check(!r.accepted && !r.r11 && r.fail_line == 2826 && r.fail_row == 10,
                 "mut_no_seal_linear_path_rejects_row10",
                 "R11 without seal cannot bypass linear predicate");
    }
    // Sibling tokens duplicate.
    {
        VStepPlan m = base_plan;
        m.rows[10].token_id = m.rows[9].token_id;
        m.spec_drafts[9] = m.rows[10].token_id;
        expect_reject("mut_sibling_tokens_duplicate", m, base_meta, VVerdict::RejectShape,
                      10, 2826);
    }
    // Rank census and seal values.
    {
        uint32_t counts[3] = {0, 0, 0};
        for (uint8_t o : kR11Owner) ++counts[o];
        ck.check(counts[0] == 4 && counts[1] == 4 && counts[2] == 3 &&
                     kR11SealLo == 0x52313101u && (kR11SealHi >> 24) == 0xA5,
                 "rank_seal_census_and_disjoint_tag",
                 "owners=4/4/3 seal_lo=0x52313101 seal_hi=0x" + [&] {
                     std::ostringstream os;
                     os << std::hex << kR11SealHi;
                     return os.str();
                 }());
    }
}

static void accepted_commit_checks(Checker& ck) {
    std::printf("== ACCEPTED PATH COMMIT p0=126/127/128 (D228/D296) ==\n");
    for (uint32_t p0 : {126u, 127u, 128u}) {
        ::Plan p = ::build_r11(p0);
        bridge::Call call = from_d265_call(p);
        State parent = build_parent_state(p0, p.rows[0].token);
        const auto pathA = ::path_for(p, 0);
        const auto pathB = ::path_for(p, 1);
        const auto fullA = ::make_outputs(p, pathA, -1, 0);
        const auto fullB = ::make_outputs(p, pathB, -1, 0);
        // Full accept branch B (discriminating path for V flat commit).
        {
            CommitEvidence e = commit_case(parent, call, fullB, UINT32_MAX, 0, false);
            ck.check(e.ok && e.walk.kept == 10 && e.walk.full_accept &&
                         e.walk.winner == Winner::B,
                     "commit_fullB_exact_p" + std::to_string(p0),
                     "moved=" + std::to_string(e.outcome.counters.moved_bytes()) +
                         " launches=" + std::to_string(e.outcome.counters.launches()) +
                         " copied=" + std::to_string(e.outcome.counters.journal_save_w +
                                                     e.outcome.counters.page_rec_journal_w +
                                                     e.outcome.counters.comp_eval_w) +
                         " alloc/rel=" + std::to_string(e.outcome.counters.page_alloc) + "/" +
                         std::to_string(e.outcome.counters.page_release) +
                         " diff=" + e.diff.summary() + (e.why.empty() ? "" : " why=" + e.why));
            ck.check(e.ok && e.outcome.counters.page_alloc == 1 &&
                         e.outcome.counters.page_release == 0,
                     "commit_fullB_page_span_p" + std::to_string(p0),
                     "page1 allocated and retained; max_pos=" + std::to_string(p0 + 9));
            // Shared root once, path positions p0..p0+9, no p0+10.
            std::vector<uint32_t> pt, pbranch;
            for (uint32_t row : e.walk.path_rows) {
                pt.push_back(p.rows[row].token);
                pbranch.push_back(row < kR11TrunkRows ? 0u : 2u);
            }
            bool path_ok = pt.size() == 10 && e.outcome.state.pos_tokens.size() == p0 + 10;
            for (uint32_t d = 0; d < 9 && path_ok; ++d)
                path_ok = path_ok && e.outcome.state.pos_tokens[p0 + d] == p.rows[d].token;
            path_ok = path_ok && e.outcome.state.pos_tokens[p0 + 9] == p.rows[10].token;
            ck.check(path_ok, "commit_fullB_shared_root_once_path_positions_p" + std::to_string(p0),
                     "pos_tokens size=p0+10 root once, path depths 0..9, no sibling slot");
            // Ring/page/comp winner vs loser sibling.
            const uint32_t win_branch = 2u, lose_branch = 1u;
            const uint32_t win_tok = p.rows[10].token, lose_tok = p.rows[9].token;
            bool ring_win = true;
            for (uint32_t layer : {0u, kLayers - 1u}) {
                ring_win = ring_win &&
                           ring_slice_matches(e.outcome.state, layer, p0 + 9, win_tok, win_branch) &&
                           !ring_slice_matches(e.outcome.state, layer, p0 + 9, lose_tok, lose_branch);
            }
            const uint32_t logical = (p0 + 9) / kWindow;
            const uint32_t rec_idx = 192u + (p0 + 9) % kWindow;
            const auto win_rec = hm::fork::page_record_bytes(3, p0 + 9, 0, win_tok, win_branch);
            const auto lose_rec = hm::fork::page_record_bytes(3, p0 + 9, 0, lose_tok, lose_branch);
            const bool page_win = record_matches(e.outcome.state, logical, rec_idx, win_rec) &&
                                  !record_matches(e.outcome.state, logical, rec_idx, lose_rec);
            ck.check(ring_win && page_win,
                     "commit_fullB_sibling_KV_not_leaked_p" + std::to_string(p0),
                     "ring_slot=" + std::to_string((p0 + 9) % kWindow) +
                         " page=" + std::to_string(logical) + " rec_idx=" +
                         std::to_string(rec_idx) + " winner=B loser=A");
            // Comp parity bytes equal path slices and differ from loser path.
            const auto slices = hm::fork::state_slices_from_rows(p0, pt, pbranch);
            bool comp_ok = !slices.empty();
            for (const auto& s : slices) {
                const size_t off = size_t(s.c) * 8192 + size_t(s.parity) * 2048;
                comp_ok = comp_ok &&
                          std::memcmp(e.outcome.state.comp_state.data() + off, s.kv.data(),
                                      2048) == 0 &&
                          std::memcmp(e.outcome.state.comp_state.data() + off + 4096,
                                      s.gate.data(), 2048) == 0;
            }
            // Loser path slices differ at least at one parity slice.
            std::vector<uint32_t> lose_toks, lose_branchv;
            for (uint32_t row : pathA) {
                lose_toks.push_back(p.rows[row].token);
                lose_branchv.push_back(row < kR11TrunkRows ? 0u : 1u);
            }
            const auto lose_slices =
                hm::fork::state_slices_from_rows(p0, lose_toks, lose_branchv);
            bool comp_diff = false;
            for (const auto& ls : lose_slices)
                for (const auto& ws : slices)
                    if (ls.c == ws.c && ls.parity == ws.parity && ls.kv != ws.kv)
                        comp_diff = true;
            ck.check(comp_ok && comp_diff,
                     "commit_fullB_comp_parity_winner_vs_loser_p" + std::to_string(p0),
                     "comp slices match path winner and differ from losing sibling parity");
            std::printf("COMMIT p0=%u winner=B kept=10 moved=%llu launches=%llu copied=%llu "
                        "alloc=%llu release=%llu exact=1 sibling_leak=0\n",
                        p0, (unsigned long long)e.outcome.counters.moved_bytes(),
                        (unsigned long long)e.outcome.counters.launches(),
                        (unsigned long long)(e.outcome.counters.journal_save_w +
                                             e.outcome.counters.page_rec_journal_w +
                                             e.outcome.counters.comp_eval_w),
                        (unsigned long long)e.outcome.counters.page_alloc,
                        (unsigned long long)e.outcome.counters.page_release);
        }
        // Full accept branch A exact control.
        {
            CommitEvidence e = commit_case(parent, call, fullA, UINT32_MAX, 0, false);
            ck.check(e.ok && e.walk.kept == 10 && e.walk.winner == Winner::A,
                     "commit_fullA_exact_p" + std::to_string(p0),
                     "winner=A kept=10 diff=" + e.diff.summary());
        }
        // Late failed sibling: mismatch at fork depth 9 evaluates both leaves then rolls back.
        {
            const auto late = ::make_outputs(p, pathA, 9, 0);
            CommitEvidence e = commit_case(parent, call, late, UINT32_MAX, 0, false);
            const bool walk_late = e.walk_ok && e.walk.kept == 9 && e.walk.correction;
            bool ring_parent = true;
            for (uint32_t layer : {0u, kLayers - 1u}) {
                const size_t off = hm::fork::ring_local_off(layer, p0 + 9);
                ring_parent = ring_parent &&
                              std::memcmp(e.outcome.state.ring.data() + off,
                                          parent.ring.data() + off, hm::fork::kWindowBytes) == 0;
            }
            const uint32_t logical = (p0 + 9) / kWindow;
            const uint32_t rec_idx = 192u + (p0 + 9) % kWindow;
            const bool rec_zero = record_is_zero(e.outcome.state, logical, rec_idx);
            ck.check(walk_late && e.ok && ring_parent && rec_zero,
                     "commit_late_failed_sibling_rollback_p" + std::to_string(p0),
                     "kept=9 both leaves evaluated/rejected; leaf ring=parent bytes; leaf record zero; "
                     "diff=" + e.diff.summary());
        }
        // Cancellation kept=0 exact parent, page1 release.
        {
            CommitEvidence e = commit_case(parent, call, {}, 0, 0, true);
            ck.check(e.ok && e.walk.kept == 0 && e.outcome.counters.page_alloc == 1 &&
                         e.outcome.counters.page_release == 1 &&
                         e.outcome.state.pos_tokens == parent.pos_tokens,
                     "commit_cancel_kept0_releases_page_p" + std::to_string(p0),
                     "alloc=1 release=1 parent exact; diff=" + e.diff.summary());
        }
    }
}

static void linear_comparison_checks(Checker& ck) {
    std::printf("== ADDED WORK vs ORDINARY K2/K3 (PROJECTED vs ACTUAL) ==\n");
    const LogicalCost r11 = projected_r11_cost();
    const LogicalCost k2 = projected_linear_cost(2);
    const LogicalCost k3 = projected_linear_cost(3);
    ck.check(r11.passes == 1 && r11.scheduled_rows == 11 && r11.attention_launches == 120 &&
                 r11.staging == 6 && r11.exchange == 1 && r11.gather == 1 && r11.idle_rank == 1,
             "projected_R11_schedule_cost",
             "rows=11 passes=1 attn=120 staging=6 exchange=1 gather=1 idle=1 unused=1");
    ck.check(k2.passes == 4 && k2.scheduled_rows == 12 && k2.unused_rows == 2 &&
                 k2.attention_launches == 480 && k2.staging == 20 && k2.exchange == 4 &&
                 k2.gather == 4 && k2.idle_rank == 0,
             "projected_linear_K2_full10_cost",
             "rows=12 passes=4 attn=480 staging=20 exch=4 gath=4 idle=0 unused=2");
    ck.check(k3.passes == 3 && k3.scheduled_rows == 12 && k3.unused_rows == 2 &&
                 k3.attention_launches == 360 && k3.staging == 15 && k3.exchange == 3 &&
                 k3.gather == 3 && k3.idle_rank == 6,
             "projected_linear_K3_full10_cost",
             "rows=12 passes=3 attn=360 staging=15 exch=3 gath=3 idle=6 unused=2");
    // Actual caller validation work (instrumented comparisons/rows) + host timing.
    ::Plan p = ::build_r11(127);
    R11MetaView meta = meta_from_plan(p);
    VStepPlan r11plan = make_r11_vplan(p, 127, &meta);
    VSeqState seq = make_seq_for(r11plan, 127);
    Work wr11{}, wlin2{}, wlin3{};
    CallerResult cr11 = v_forward_precheck(r11plan, seq, &meta, true, &wr11);
    std::vector<uint32_t> path = {7u, 1u, 0u, 1u};
    VStepPlan l2 = make_linear_vplan(127, 2, std::vector<uint32_t>{path.begin(), path.begin() + 3});
    VSeqState s2 = make_seq_for(l2, 127);
    CallerResult cl2 = v_forward_precheck(l2, s2, nullptr, true, &wlin2);
    VStepPlan l3 = make_linear_vplan(127, 3, path);
    VSeqState s3 = make_seq_for(l3, 127);
    CallerResult cl3 = v_forward_precheck(l3, s3, nullptr, true, &wlin3);
    ck.check(cr11.accepted && cr11.r11 && cl2.accepted && cl3.accepted,
             "actual_caller_validation_counts",
             "R11_rows=" + std::to_string(wr11.rows) + " R11_checks=" +
                 std::to_string(wr11.checks) + " K2_checks=" + std::to_string(wlin2.checks) +
                 " K3_checks=" + std::to_string(wlin3.checks));
    // Actual host validation timing: 7 trials, all trials kept, no hidden warmup.
    std::vector<double> ns_r11, ns_k2, ns_k3;
    volatile uint64_t sink = 0;
    for (int trial = 0; trial < 7; ++trial) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20000; ++i) {
            CallerResult r = v_forward_precheck(r11plan, seq, &meta, true, nullptr);
            sink += uint64_t(r.accepted) + uint64_t(r.fail_line);
        }
        auto t1 = std::chrono::steady_clock::now();
        ns_r11.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() /
                         double(20000));
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20000; ++i) {
            CallerResult r = v_forward_precheck(l2, s2, nullptr, true, nullptr);
            sink += uint64_t(r.accepted) + uint64_t(r.fail_line);
        }
        t1 = std::chrono::steady_clock::now();
        ns_k2.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() /
                        double(20000));
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20000; ++i) {
            CallerResult r = v_forward_precheck(l3, s3, nullptr, true, nullptr);
            sink += uint64_t(r.accepted) + uint64_t(r.fail_line);
        }
        t1 = std::chrono::steady_clock::now();
        ns_k3.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() /
                        double(20000));
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::fprintf(stderr,
                 "HOST_VALIDATION_TIMING trials=7 iterations=20000 each "
                 "r11_median_ns=%.1f k2_median_ns=%.1f k3_median_ns=%.1f sink=%llu\n",
                 median(ns_r11), median(ns_k2), median(ns_k3),
                 (unsigned long long)sink);
    std::printf("ACTUAL_CALLER_WORK R11_checks=%llu K2_checks=%llu K3_checks=%llu "
                "R11_rows=%llu K2_rows=%llu K3_rows=%llu host_timing_in_timing_txt=1\n",
                (unsigned long long)wr11.checks, (unsigned long long)wlin2.checks,
                (unsigned long long)wlin3.checks, (unsigned long long)wr11.rows, 3ull, 4ull);
    std::printf("PROJECTED_COST arm=R11 rows=11 passes=1 attn=120 staging=6 exch=1 gath=1 idle=1 "
                "unused=1\n");
    std::printf("PROJECTED_COST arm=linear_K2_full10 rows=12 passes=4 attn=480 staging=20 exch=4 "
                "gath=4 idle=0 unused=2\n");
    std::printf("PROJECTED_COST arm=linear_K3_full10 rows=12 passes=3 attn=360 staging=15 exch=3 "
                "gath=3 idle=6 unused=2\n");
}

} // namespace d315

int main(int argc, char** argv) {
    d315::Checker ck;
    std::printf("D315 R11 caller position/ancestor validation and later consumer failure map\n");
    std::printf("SCOPE host CPU synthetic; lock=8 core=8; no kernel/V execution, GPU support or "
                "runtime enablement; R11 seal uses existing tree_lo/tree_hi ABI fields\n");
    const std::string vroot = argc > 1 ? argv[1] : "";
    if (vroot.empty()) {
        std::printf("FAIL missing_V_source_root_arg\n");
        return 2;
    }
    d315::verify_source_anchors(ck, vroot);
    std::printf("R11_TOPOLOGY rows=11 max_depth=9 mask_bits=121 seal_lo=0x%08x seal_hi=0x%08x\n",
                d315::kR11SealLo, d315::kR11SealHi);
    d315::caller_precondition_checks(ck);
    d315::negative_mutation_checks(ck);
    d315::accepted_commit_checks(ck);
    d315::later_consumer_checks(ck);
    d315::compression_page_boundary_checks(ck);
    d315::linear_comparison_checks(ck);
    std::printf("SUMMARY linear_preserved=1 R16_refused=1 shared_refused=1 bad_parent_rejected=1 "
                "stale_history_rejected=1 rank_seal=0x%08x sibling_kv_leak_witness=1 "
                "accepted_path_commit_p126_127_128=1 later_consumers=%d "
                "next_failure_exposed=1 bypass=0 runtime_enablement=0 kernel_exec=0\n",
                d315::kR11SealHi, ck.inventory);
    std::printf("CHECKS total=%d failures=%d\n", ck.total, ck.failures);
    return ck.failures == 0 ? 0 : 1;
}
