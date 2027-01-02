// memrecon.cpp - B5 executable per-rank memory reconciliation for HaloMesh.
// Isolated development artifact. Reads nothing at run time; every constant is
// transcribed from the assigned read-only inputs and re-verified by
// source_audit.sh. Exact unsigned arithmetic only, no floating point in any
// quantity that feeds a decision.
//
// Build: g++ -std=c++20 -O2 -Wall -Wextra -o memrecon memrecon.cpp
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using u64 = uint64_t;

// ---------------------------------------------------------------- overflow
struct Ovf { bool hit = false; std::string where; };
Ovf g_ovf;
u64 add(u64 a, u64 b, const char *where) {
    if (a > UINT64_MAX - b) { if (!g_ovf.hit) { g_ovf.hit = true; g_ovf.where = where; } return UINT64_MAX; }
    return a + b;
}
u64 mul(u64 a, u64 b, const char *where) {
    if (a && b > UINT64_MAX / a) { if (!g_ovf.hit) { g_ovf.hit = true; g_ovf.where = where; } return UINT64_MAX; }
    return a * b;
}
u64 pad256(u64 b) { return (b + 255) & ~u64(255); }
u64 ceil_div(u64 a, u64 b) { return b ? (a + b - 1) / b : 0; }

// ------------------------------------------------------------- source facts
#define K_KERNELS   "W include/halomesh_kernels.h"
#define K_ENGINEH   "W include/halomesh_engine.h"
#define K_TRANSPORT "W transport/include/halomesh_transport.h"
#define K_RT        "W runtime/src/runtime_internal.hpp"
#define K_WS        "W runtime/src/workspace.cpp"
#define K_ENG       "W runtime/src/engine.cpp"
#define K_PFX       "W runtime/src/prefix.cpp"
#define K_SNAP      "W runtime/src/snapshot.cpp"
#define K_SPEC      "W runtime/src/spec.cpp"
#define K_GROUPED   "W hip/grouped.hpp"
#define K_LINEAR    "W hip/linear.hip"
#define K_AG        "V runtime/src/engram_allgather.hpp"
#define K_FABRIC    "W transport/src/rdma_fabric.cpp"
#define G_PFX       "G src/prefix.rs"
#define G_SCHED     "G src/scheduler.rs"
#define G_MAIN      "G src/main.rs"
#define G_HTTP      "G src/http.rs"

namespace k {
constexpr u64 KV_PAGE_BYTES   = 113920;    // K_KERNELS HM_KV_PAGE_BYTES
constexpr u64 KV_PAGE_SLOTS   = 37701;     // K_ENGINEH HM_KV_PAGE_SLOTS
constexpr u64 CONTEXT_MAX     = 1048576;   // K_KERNELS HM_CONTEXT_MAX
constexpr u64 PAGE_TOKENS     = 128;       // K_KERNELS HM_PAGE_TOKENS
constexpr u64 PAGE_ROWS       = 320;       // K_KERNELS HM_PAGE_ROWS
constexpr u64 LATENT_BYTES    = 288;       // K_KERNELS HM_LATENT_BYTES
constexpr u64 KEY_BYTES       = 68;        // K_KERNELS HM_KEY_BYTES
constexpr u64 PAGE_KEY_OFFSET = 92160;     // K_KERNELS HM_PAGE_KEY_OFFSET
constexpr u64 KV_GROUP_BYTES  = 356;       // K_KERNELS HM_KV_BYTES
constexpr u64 GROUP_BYTES     = 68;        // K_KERNELS HM_GROUP_BYTES (sizeof(Group))
constexpr u64 WINDOW_BYTES    = 528;       // K_KERNELS HM_WINDOW_BYTES
constexpr u64 STEP_MAX_SLOTS  = 256;       // K_ENGINEH HM_STEP_MAX_SLOTS
constexpr u64 PREFILL_RING    = 8192;      // K_ENGINEH HM_STEP_PREFILL_RING_TOKENS
constexpr u64 WORLD_SIZE      = 3;         // K_ENGINEH HM_ENGINE_WORLD_SIZE
constexpr u64 ENGRAM_ROW_SLOT = 272;       // K_TRANSPORT HM_ENGRAM_ROW_SLOT_BYTES
constexpr u64 RDMA_MAX_PAYLOAD= 80ull<<20; // K_TRANSPORT HM_RDMA_MAX_PAYLOAD_BYTES
constexpr u64 RDMA_RING_DEPTH = 8;         // K_TRANSPORT HM_RDMA_RING_DEPTH
constexpr u64 RDMA_LINKS      = 2;         // K_TRANSPORT HM_RDMA_LINKS
constexpr u64 RDMA_CTRL_STEPS = 64;        // K_TRANSPORT HM_RDMA_CONTROL_STEPS
constexpr u64 RDMA_CTRL_BYTES = 4096;      // K_TRANSPORT HM_RDMA_CONTROL_BYTES
constexpr u64 LINK_PAGE       = 4096;      // K_FABRIC alloc_aligned(4096)

constexpr u64 HIDDEN=5120, VOCAB=129280, LAYERS=40, HEAD_DIM=512, KV_DIM=512, Q_LORA=1280;
constexpr u64 EXPERTS=384, TOP_K=6, MOE_INTER=2304, WINDOW=128, INDEX_TOPK=512;
constexpr u64 CAND_BLOCKS=2048, MTP_LAYERS=3, MTP_EXPERTS=128, MTP_TOPK=3, MTP_BLOCK=5;
constexpr u64 DFLY_ROWS=6, DSP2_BLOCK=8, DSP2_SLOTS=16, DSP2_SPINE=512, DSP2_P1TOPK=1024;
constexpr u64 DSP2_AUX=4, DSP2_TAIL_INTER_DEFAULT=5120, HC_MULT=4, ENGRAM_LAYERS_N=2;
constexpr u64 INDEX_DIM=128;

constexpr u64 MAX_ROWS        = PREFILL_RING;
constexpr u64 MAX_SEQ_SLOTS   = STEP_MAX_SLOTS;
constexpr u64 ATTN_BATCH_ROWS = MAX_ROWS/2;
constexpr u64 SPEC_BATCH_ROWS = 576;
constexpr u64 SPEC_MAX_DRAFTS = 512;
constexpr u64 SPEC_SLOTS      = STEP_MAX_SLOTS;
constexpr u64 PAGE_TABLE_STRIDE = CONTEXT_MAX/PAGE_TOKENS;
constexpr u64 MTP_STAGES      = 3;
constexpr u64 ATTN_BATCH_WIDTH= SPEC_SLOTS*(WINDOW-1)+SPEC_BATCH_ROWS*(1+INDEX_TOPK);
constexpr u64 GATHER_BYTES    = ATTN_BATCH_ROWS*Q_LORA*2;
constexpr u64 RDMA_PAYLOAD_RT = ATTN_BATCH_ROWS*HIDDEN*4;
constexpr u64 TMP_F32_BYTES   = 32ull<<20;
constexpr u64 TMP_BF16_BYTES  = 64ull<<20;
constexpr u64 TMP_U32_BYTES   = 256ull<<10;
constexpr u64 SEQ_PT_TMP_ROWS = 64;
constexpr u64 SEQ_PT_TMP_BYTES= SEQ_PT_TMP_ROWS*PAGE_TABLE_STRIDE*4;
constexpr u64 ENGRAM_CHUNK_ROWS = 256;
constexpr u64 ENGRAM_LAYER_BYTES = MAX_ROWS*8*ENGRAM_ROW_SLOT;
constexpr u64 ENGRAM_LANDING_BYTES = 2*2*ENGRAM_LAYER_BYTES;
constexpr u64 ENGRAM_RESERVE  = 256ull<<20;
constexpr u64 TIER1_BYTES_ROW = 384;
constexpr u64 ENGRAM_EMBED_BYTES = ENGRAM_CHUNK_ROWS*2048*2;
constexpr u64 ENGRAM_KV_BYTES = ENGRAM_CHUNK_ROWS*25600*2;
constexpr u64 ATTN_KV_BYTES   = (ATTN_BATCH_WIDTH > SPEC_SLOTS*(WINDOW+MTP_BLOCK)
                                ? ATTN_BATCH_WIDTH : SPEC_SLOTS*(WINDOW+MTP_BLOCK))*HEAD_DIM*2;
constexpr u64 ATTN_IDX_BYTES  = ATTN_BATCH_WIDTH*4;
constexpr u64 ATTN_IDX_BATCH_BYTES = ATTN_BATCH_ROWS*(WINDOW+INDEX_TOPK)*4;
constexpr u64 INDEX_LOGITS_BYTES = 128ull<<20;
constexpr u64 INDEX_SCRATCH_BYTES = 36ull<<20;
constexpr u64 DEDUP_CHUNK_ROWS= 64;
constexpr u64 MOE_GROUPED_MAX_ROWS = ATTN_BATCH_ROWS;
constexpr u64 SPEC_Q_MAX_HEAD_ROWS = 43104;
constexpr u64 SPEC_Q_SLAB_ROWS  = 64;
constexpr u64 SPEC_Q_LOGITS_BYTES = SPEC_Q_SLAB_ROWS*SPEC_Q_MAX_HEAD_ROWS*4;
constexpr u64 SPEC_SNAP_WIN_BYTES = LAYERS*WINDOW*WINDOW_BYTES;
constexpr u64 JOURNAL_BYTES   = LAYERS*SPEC_BATCH_ROWS*WINDOW_BYTES;
constexpr u64 SPEC_SNAP_COMP_BYTES = 3*4*KV_DIM*4;
constexpr u64 SPEC_COMP_MAX_ROWS = SPEC_BATCH_ROWS;
constexpr u64 SPEC_SNAP_COMP_SAVE_OFF =
    (JOURNAL_BYTES + STEP_MAX_SLOTS*SPEC_SNAP_COMP_BYTES + 255) & ~u64(255);
constexpr u64 SPEC_SNAP_BYTES = SPEC_SNAP_COMP_SAVE_OFF + 3*2*SPEC_COMP_MAX_ROWS*KV_DIM*4;
constexpr u64 PREFIX_SLOTS    = 128;
constexpr u64 PREFIX_DRAFT_OFF= SPEC_SNAP_WIN_BYTES+SPEC_SNAP_COMP_BYTES;
constexpr u64 PREFIX_MTP_BYTES= MTP_STAGES*WINDOW*KV_DIM*2;
constexpr u64 DFLY_WINDOW_BYTES = 3*WINDOW*KV_DIM*2;
constexpr u64 PREFIX_DFLY_WINDOW = PREFIX_DRAFT_OFF + HIDDEN*2 + 3*INDEX_TOPK*4;
constexpr u64 PREFIX_DFLY_BYTES = PREFIX_DFLY_WINDOW-PREFIX_DRAFT_OFF + DFLY_WINDOW_BYTES;
constexpr u64 CP_OPS          = 1+2*LAYERS+2*ENGRAM_LAYERS_N;
constexpr u64 VISION_SCRATCH_BYTES = 13504ull*10240+18432ull*1024+39424ull*2048+4096;
constexpr u64 VISION_SLOT_BYTES = 1024*HIDDEN*2;
constexpr u64 SNAPSHOT_STAGE_BYTES = 32ull<<20;
constexpr u64 TOKEN_HISTORY_CAP = 65536;
constexpr u64 MAX_PLAN_WORDS  = 18 + 27*STEP_MAX_SLOTS + 7*MAX_ROWS;

constexpr u64 SIZEOF_EXPERT     = 48;
constexpr u64 SIZEOF_EXPERT_U2  = 144;
constexpr u64 SIZEOF_ATTN_BATCH = 14368;
constexpr u64 SIZEOF_CP_BUFFERS = 16;
constexpr u64 SIZEOF_DECODE_STATE = 64;

constexpr u64 AG_LAYERS = 2, AG_WKV_W = 52428800, AG_WKV_S = 51200;
constexpr u64 AG_EMBED_ALL = 3*ENGRAM_EMBED_BYTES;
constexpr u64 AG_PARTIAL_F32 = ENGRAM_CHUNK_ROWS*25600*4;
} // namespace k

namespace g {
constexpr u64 PAGE_TOKENS      = 128;
constexpr u64 PAGE_PAYLOAD     = 113920;
constexpr u64 RING_STATE       = 528ull*40*128;
constexpr u64 RING_ALIGN       = 1966;
constexpr u64 ACTIVE_WINDOW_RING = RING_STATE+RING_ALIGN;
constexpr u64 COMPRESSOR_STATE = 24576;
constexpr u64 CHECKPOINT_BYTES = ACTIVE_WINDOW_RING+COMPRESSOR_STATE;
constexpr u64 ACTIVE_SEQ_STATE = ACTIVE_WINDOW_RING+COMPRESSOR_STATE;
constexpr u64 DEFAULT_KV_POOL  = 4ull<<30;
constexpr u64 DEFAULT_MAX_SEQS = 256;
constexpr u64 MAX_BATCH_TOKENS = 8192;
constexpr u64 PREFILL_CHUNK_CAP= 512;
constexpr u64 MAX_VERIFY_PER_SLOT = 8;
constexpr u64 MAX_VERIFY_PER_BATCH = 512;
} // namespace g

// ------------------------------------------------------------------- config
struct Config {
    u64 sessions = 8, input_tokens = 409600, gen_tokens = 0, ranks = 3;
    u64 node_budget = 0, backbone = 0, drafter = 0;
    u64 kv_pool_bytes = k::KV_PAGE_SLOTS*k::KV_PAGE_BYTES;
    u64 engram_hot_bytes = 0, engram_pin_rows = 0;
    u64 max_context_tokens = k::CONTEXT_MAX;
    u64 prefix_shared_tokens = 0;
    u64 cold_prefill_extra = 0, cold_prefill_tokens = 0;
    u64 spec_drafts = 0, dfly_kv_pages = 0;
    u64 dspine2_tail_inter = k::DSP2_TAIL_INTER_DEFAULT;
    u64 reserve_bytes = 0, user_quota = 0;
    u64 dfly_layers = 0, dspine2_layers = 0, mtp_layers_loaded = 3, vision_cache_slots = 0;
    std::string drafter_kind = "mtp";
    bool pingpong = true, hip_graphs = true, cp_graph = false;
    bool gpu_spin_sync = true, rdma_zero_copy = true, engram_allgather = false;
    bool suffix_index = true, snapshots = false, vision = false, u2_descriptors = true;
    bool publish_checkpoints = true, prefix_cache = true;
    std::string inject_drop;
    bool inject_mix_prefix_shared = false;
    std::string json_path;
    bool table = false, selftest = false, dump_constants = false;
};

// ------------------------------------------------------------------ ledger
enum class Kind { Resident, Reserve, Info };
struct Term {
    std::string id, group, where, note;
    u64 bytes = 0, control = 0;
    Kind kind = Kind::Resident;
    bool required = true;
};
struct Ledger {
    std::vector<Term> terms;
    void add(const std::string &id, const std::string &group, u64 bytes,
             const std::string &where, const std::string &note,
             u64 control = 0, Kind kind = Kind::Resident, bool required = true) {
        terms.push_back({id, group, where, note, bytes, control, kind, required});
    }
    const Term *find(const std::string &id) const {
        for (const auto &t : terms) if (t.id == id) return &t;
        return nullptr;
    }
};

// ------------------------------------------------- MoE scratch size helpers
u64 expert_rows(u64 m, u64 experts) {
    if (6*m <= 16*experts) return 16;
    return 6*m < 32*experts ? 32 : 64;
}
u64 tile_limit(u64 m, u64 experts) {
    u64 active = 6*m < experts ? 6*m : experts;
    return active + (6*m - active)/expert_rows(m, experts);
}
u64 tile_capacity(u64 m, u64 experts) {
    if (6*m <= 16*experts) return tile_limit(m, experts);
    u64 dense = experts + (6*m + 31)/32;
    return dense < 2*experts ? 2*experts : dense;
}
u64 moe_grouped_scratch_bytes(u64 m, u64 kk, u64 h, u64 experts) {
    if (!m || m > 65535 || !kk || kk % 32 || kk > 65536 || !h || h % 32 || h > 65536 ||
        experts < 6 || experts > 512) return 0;
    return m*(2*(6*kk + 7*h) + 4*(7*(h/32) + 7)) + 4 + tile_capacity(m, experts)*12;
}
u64 schedule_bytes(u64 m) {
    u64 rows = m <= 16 ? 16 : 64;
    u64 raw = 4 + 4*rows + 8*rows*(2+rows)*4 + 4;
    return (raw + 15) & ~u64(15);
}
u64 moe_dedup_scratch_bytes(u64 m, u64 kk, u64 h, u64 experts, u64 topk) {
    if (!m || m > 64 || !topk || topk > 8 || experts < topk || experts > 512 ||
        !kk || kk % 32 || kk > 65536 || !h || h % 32 || h > 65536) return 0;
    u64 jobs = m*(topk+1);
    return schedule_bytes(m) + jobs*kk*2 + ((jobs*h + m*kk)/32)*k::GROUP_BYTES;
}

// -------------------------------------------------------------- workspace
struct Arena {
    u64 total = 0, private_lane = 0, grouped = 0;
    std::vector<std::pair<std::string,u64>> regions;
    bool dual = true;
    void region(const std::string &name, u64 bytes) {
        u64 p = pad256(bytes);
        regions.push_back({name, p});
        total = add(total, p, "arena");
    }
    void sliced(const std::string &name, u64 stride) { region(name, k::MAX_ROWS*stride); }
    void scratch(const std::string &name, u64 bytes) {
        u64 one = pad256(bytes);
        region(name, dual ? 2*one : one);
        if (dual) private_lane = add(private_lane, one, "private_lane");
    }
};

void build_workspace(const Config &c, Ledger &L, Arena &A, std::vector<std::string> &manifest) {
    const bool dfly = c.drafter_kind == "dfly";
    const bool dspine2 = c.drafter_kind == "dspine2";
    const bool ext = dfly || dspine2;
    A.dual = c.pingpong;

    const u64 grouped = moe_grouped_scratch_bytes(k::MOE_GROUPED_MAX_ROWS, k::HIDDEN,
                                                  k::MOE_INTER/3, k::EXPERTS);
    const u64 target = moe_dedup_scratch_bytes(k::DEDUP_CHUNK_ROWS, k::HIDDEN,
                                               k::MOE_INTER/3, k::EXPERTS, k::TOP_K);
    const u64 draft = moe_dedup_scratch_bytes(k::DEDUP_CHUNK_ROWS, k::HIDDEN,
                                              k::MOE_INTER/3, k::MTP_EXPERTS, k::MTP_TOPK);
    A.grouped = pad256(grouped);

    A.region("h_bf16", k::MAX_ROWS*k::HC_MULT*k::HIDDEN*2);
    A.region("h_bf16_b", k::MAX_ROWS*k::HC_MULT*k::HIDDEN*2);
    A.region("x_norm", k::MAX_ROWS*k::HIDDEN*2);
    A.region("attn_out_x", k::MAX_ROWS*k::HIDDEN*2);
    A.region("ffn_out_x", k::MAX_ROWS*k::HIDDEN*2);
    A.sliced("kv_full", k::KV_DIM*2);
    A.sliced("qr_full", k::Q_LORA*2);
    A.sliced("q_buf", 24*k::HEAD_DIM*2);
    A.sliced("attn_packed", 24*k::WINDOW_BYTES);
    A.sliced("packed_qkv", k::WINDOW_BYTES);
    A.scratch("window_tmp", (k::ATTN_BATCH_ROWS+k::WINDOW)*k::WINDOW_BYTES);
    A.region("topk_pos", k::MAX_ROWS*k::INDEX_TOPK*4);
    A.region("cand_ids", k::MAX_ROWS*k::CAND_BLOCKS*4);
    A.region("main_hidden", dfly ? 0 : k::MAX_ROWS*(dspine2 ? k::DSP2_AUX : k::MTP_LAYERS)*k::HIDDEN*2);
    A.region("img_embed", k::MAX_ROWS*k::HIDDEN*2);
    A.sliced("hc_mix", 24*4);
    A.region("hc_attn24", k::MAX_ROWS*24*4);
    A.region("hc_ffn24", k::MAX_ROWS*24*4);
    A.region("pre_mix", k::MAX_ROWS*4*4);
    A.sliced("gate_ids", 6*4);
    A.sliced("gate_routes", 6*4);
    A.sliced("gate_logits", k::EXPERTS*4);
    A.sliced("moe_f32", k::HIDDEN*4);
    A.scratch("moe_groups", 1u<<20);
    A.region("moe_grouped_scratch", A.dual ? 2*A.grouped : A.grouped);
    A.scratch("moe_dedup_scratch", std::max(target, draft));
    A.scratch("moe_counts", k::EXPERTS*4);
    A.scratch("moe_offsets", (k::EXPERTS+1)*4);
    A.scratch("moe_jobs", k::MOE_GROUPED_MAX_ROWS*k::TOP_K*4);
    A.sliced("index_q_packed", 32*68);
    A.sliced("index_weights", 32*4);
    A.sliced("index_lengths", 4);
    A.scratch("index_logits", k::INDEX_LOGITS_BYTES);
    A.sliced("index_q_bf16", 4096*2);
    A.scratch("coll_f32", 4u<<20);
    A.scratch("tmp_f32", k::TMP_F32_BYTES);
    A.scratch("tmp_bf16", k::TMP_BF16_BYTES);
    A.scratch("tmp_u32", k::TMP_U32_BYTES);
    A.region("row_pos_dev", k::MAX_ROWS*4);
    A.region("decode", k::SIZEOF_DECODE_STATE);
    A.region("row_token_dev", k::MAX_ROWS*4);
    A.region("row_embed_row_dev", k::MAX_ROWS*4);
    A.region("row_kind_dev", k::MAX_ROWS);
    A.region("row_mask_dev", k::MAX_ROWS);
    A.region("attn_kv", k::ATTN_KV_BYTES);
    A.region("attn_idx", k::ATTN_IDX_BYTES);
    A.scratch("attn_idx_batch", k::ATTN_IDX_BATCH_BYTES);
    A.scratch("seq_page_table_tmp", k::SEQ_PT_TMP_BYTES);
    A.sliced("comp_in", k::KV_DIM*2);
    A.sliced("comp_latent", k::KV_DIM*2);
    A.sliced("comp_key", k::INDEX_DIM*2);
    A.sliced("comp_kv_f32", k::KV_DIM*4);
    A.sliced("comp_gate_f32", k::KV_DIM*4);
    A.sliced("comp_kv_pairs", k::KV_DIM*4);
    A.sliced("comp_gate_pairs", k::KV_DIM*4);
    A.sliced("group_start_dev", 4);
    A.sliced("group_last_dev", 4);
    A.scratch("hc_counters", 256);
    A.scratch("eng_embed", k::ENGRAM_EMBED_BYTES);
    A.scratch("eng_kv_bf16", k::ENGRAM_KV_BYTES);
    if (c.engram_allgather) {
        A.scratch("eng_embed_all", k::AG_EMBED_ALL);
        A.scratch("eng_partial_f32", k::AG_PARTIAL_F32);
    }
    const u64 biases = k::LAYERS*k::EXPERTS + k::MTP_LAYERS*k::MTP_EXPERTS;
    A.region("gate_bias_buf", biases*4);
    A.region("gate_bias_vl_buf", biases*4);
    A.region("window_ring", k::MAX_SEQ_SLOTS*k::SPEC_SNAP_WIN_BYTES);
    A.region("mtp_ring", ext ? 0 : k::MAX_SEQ_SLOTS*k::MTP_STAGES*k::WINDOW*k::KV_DIM*2);
    A.region("dfly_hidden", ext ? k::MAX_SEQ_SLOTS*k::HIDDEN*2 : 0);
    A.region("dfly_picks", ext ? k::MAX_SEQ_SLOTS*3*k::INDEX_TOPK*4 : 0);
    A.region("dfly_topk_save", ext ? k::SPEC_COMP_MAX_ROWS*3*k::INDEX_TOPK*4 : 0);
    A.region("page_table_dev", k::MAX_SEQ_SLOTS*k::PAGE_TABLE_STRIDE*4);
    A.region("comp_state", k::MAX_SEQ_SLOTS*k::SPEC_SNAP_COMP_BYTES);
    A.region("dfly_window", ext ? k::MAX_SEQ_SLOTS*k::DFLY_WINDOW_BYTES : 0);
    A.region("dfly_staged", dfly ? 3*k::MAX_ROWS*k::KV_DIM*2 : 0);
    A.region("dspine2_u_state", dspine2 ? k::DSP2_SLOTS*k::DSP2_BLOCK*k::DSP2_SPINE*4 : 0);
    A.region("dspine2_cand_ids", dspine2 ? k::DSP2_SLOTS*k::DSP2_BLOCK*k::DSP2_P1TOPK*4 : 0);
    A.region("dspine2_cand_vals", dspine2 ? k::DSP2_SLOTS*k::DSP2_BLOCK*k::DSP2_P1TOPK*4 : 0);
    const u64 tail_inter = dspine2 ? c.dspine2_tail_inter : 0;
    A.region("dspine2_tail_gh", dspine2 ? k::DSP2_SLOTS*(k::DSP2_BLOCK-1)*tail_inter*2 : 0);
    A.region("dspine2_tail_uh", dspine2 ? k::DSP2_SLOTS*(k::DSP2_BLOCK-1)*tail_inter*2 : 0);
    A.region("dspine2_tail_rms", dspine2 ? k::DSP2_SLOTS*(k::DSP2_BLOCK-1)*4 : 0);
    A.region("dspine2_swa_tmp", dspine2 ? 3*k::WINDOW*k::KV_DIM*2 : 0);
    A.region("spec_snap", k::SPEC_SNAP_BYTES);
    A.region("spec_q_logits", k::SPEC_Q_LOGITS_BYTES);

    const u64 pages = std::min<u64>(k::KV_PAGE_SLOTS, c.kv_pool_bytes/k::KV_PAGE_BYTES);
    const u64 global = ext ? std::min<u64>(c.dfly_kv_pages, pages) : 0;
    A.region("dfly_global_kv", global*k::WINDOW*k::KV_DIM*2);
    const u64 pfx = k::PREFIX_DRAFT_OFF + (dfly ? k::PREFIX_DFLY_BYTES : k::PREFIX_MTP_BYTES);
    A.region("prefix_storage", k::PREFIX_SLOTS*pfx);

    L.add("workspace_arena", "workspace", A.total, K_WS,
          "one hipMalloc arena, " + std::to_string(A.regions.size()) + " padded regions");
    manifest.push_back("workspace_arena");
    for (const auto &r : A.regions) {
        if (r.second == 0) continue;
        L.add("arena." + r.first, "workspace_region", r.second, K_WS,
              "padded region inside workspace_arena", 0, Kind::Info, false);
    }

    const u64 pool_pages = pages + (c.hip_graphs ? 1 : 0);
    L.add("kv_page_pool", "kv", mul(pool_pages, k::KV_PAGE_BYTES, "kv_pool"),
          K_WS " size.pages / " K_ENG " hipMalloc(&e.kv_pages)",
          std::to_string(pool_pages) + " pages = " + std::to_string(pages) +
          " usable + " + (c.hip_graphs ? "1" : "0") + " graph page");
    manifest.push_back("kv_page_pool");

    u64 desc = k::LAYERS*((k::EXPERTS+1)*k::SIZEOF_EXPERT +
                          (c.u2_descriptors ? k::EXPERTS*k::SIZEOF_EXPERT_U2 : 0));
    desc = add(desc, c.mtp_layers_loaded*((k::MTP_EXPERTS+1)*k::SIZEOF_EXPERT +
                (c.u2_descriptors ? k::MTP_EXPERTS*k::SIZEOF_EXPERT_U2 : 0)), "desc");
    if (dfly) desc = add(desc, c.dfly_layers*k::MTP_EXPERTS*k::SIZEOF_EXPERT, "desc");
    if (dspine2) desc = add(desc, c.dspine2_layers*(k::MTP_EXPERTS+1)*k::SIZEOF_EXPERT, "desc");
    L.add("expert_descriptors", "device_aux", desc, K_ENG " experts_dev/experts_u2_dev",
          "device descriptor arrays, not weights");
    manifest.push_back("expert_descriptors");

    u64 signals = 0;
    u64 staging = k::MAX_ROWS*k::TOP_K*4*4 + 2*k::LAYERS*k::SIZEOF_ATTN_BATCH +
                  k::MAX_ROWS*2*4 + k::ENGRAM_LANDING_BYTES +
                  k::GATHER_BYTES*(1 + (A.dual?1u:0u)) + (A.dual?4096u:0u) +
                  ((c.gpu_spin_sync && c.rdma_zero_copy) ? 4096u : 0u);
    if (c.cp_graph) {
        signals = (3*k::CP_OPS - 2*k::ENGRAM_LAYERS_N)*8;
        staging = add(staging, k::CP_OPS*k::SIZEOF_CP_BUFFERS, "staging");
    }
    L.add("host_staging", "host", staging, K_WS " size.staging",
          "pinned host staging inside WorkspaceBytes::total()");
    manifest.push_back("host_staging");
    L.add("device_signals", "device_aux", signals + 4, K_WS " size.signals + device_error",
          "cp_graph signals plus the 4-byte device_error word");
    manifest.push_back("device_signals");
    L.add("host_signals_block", "host", 4096, K_ENG " coherent_alloc(4096)",
          "one coherent page holding both lanes' PipeSignals");
    manifest.push_back("host_signals_block");
}

void build_rdma(const Config &c, Ledger &L, std::vector<std::string> &manifest) {
    const u64 stride = (k::RDMA_PAYLOAD_RT + 4095) & ~u64(4095);
    const u64 slots = k::RDMA_RING_DEPTH;
    const u64 pool = mul(stride, slots, "rdma_pool");
    L.add("rdma_pools", "rdma", mul(pool, 4, "rdma_pools"), K_FABRIC " create_engine pools[]",
          "4 registered pools x " + std::to_string(slots) + " slots x " +
          std::to_string(stride) + " B (tx, out, rx link0, rx link1)");
    manifest.push_back("rdma_pools");
    L.add("rdma_link_scratch", "rdma", k::RDMA_LINKS*5*k::LINK_PAGE,
          K_FABRIC " alloc_aligned(4096) x5 per link",
          "credit_src, dummy, credit_target, inline_rx, inline_rx_tx");
    manifest.push_back("rdma_link_scratch");
    L.add("rdma_control_ring", "rdma", k::RDMA_CTRL_STEPS*k::RDMA_CTRL_BYTES,
          K_FABRIC " control_ring", "64 x 4096 B");
    manifest.push_back("rdma_control_ring");
    (void)c;
}

void build_engram(const Config &c, Ledger &L, std::vector<std::string> &manifest) {
    u64 budget = c.engram_hot_bytes, pin_bytes = 0, tier1_bytes = 0;
    if (budget > k::ENGRAM_RESERVE) {
        budget -= k::ENGRAM_RESERVE;
        u64 rows = c.engram_pin_rows;
        if (rows*k::ENGRAM_ROW_SLOT > budget) rows = budget/k::ENGRAM_ROW_SLOT;
        pin_bytes = rows*k::ENGRAM_ROW_SLOT;
        budget -= pin_bytes;
        u64 t1 = budget/2/k::TIER1_BYTES_ROW;
        if (t1 > 10000000) t1 = 10000000;
        if (t1 < 2) t1 = 0;
        tier1_bytes = t1*k::TIER1_BYTES_ROW;
    }
    L.add("engram_tier0_pin", "engram", pin_bytes, K_ENG " engram_policy",
          "Layer-1 family pin; rows need the Engram column layout (input)");
    manifest.push_back("engram_tier0_pin");
    L.add("engram_tier1_cache", "engram", tier1_bytes, K_ENG " engram_policy",
          "tier-1 hot rows at " + std::to_string(k::TIER1_BYTES_ROW) + " B/row");
    manifest.push_back("engram_tier1_cache");
    L.add("engram_required_reserve", "reserve", k::ENGRAM_RESERVE, K_RT " kEngramReserve",
          "carved out of engram_hot_bytes before any pin; headroom, never resident",
          0, Kind::Reserve);
    manifest.push_back("engram_required_reserve");
    if (c.engram_allgather) {
        L.add("engram_peer_wkv", "engram",
              k::AG_LAYERS*2*(k::AG_WKV_W + k::AG_WKV_S),
              "V runtime/src/engine.cpp setup_engram_wkv_peers",
              "root-only replicated peer FP8 wkv weights and UE8M0 scales");
        manifest.push_back("engram_peer_wkv");
    }
}

// ------------------------------------------------------- KV live occupancy
struct KvShape {
    u64 history_pages = 0, generation_pages = 0;
    u64 speculative_pages = 0, checkpoint_pinned_pages = 0, cold_prefill_pages = 0;
    u64 total_pages = 0;
    u64 fragmentation_tokens = 0;   // waste inside the counted pages
    u64 rollback_pinned_pages = 0;  // subset of history+generation, not additive
    u64 tokens_live = 0;
};

KvShape kv_shape(const Config &c, bool mix_prefix_shared) {
    KvShape s;
    const u64 per_tokens = add(c.input_tokens, c.gen_tokens, "tokens");
    const u64 per_pages = ceil_div(per_tokens, k::PAGE_TOKENS);
    const u64 hist_each = ceil_div(c.input_tokens, k::PAGE_TOKENS);
    const u64 gen_each = per_pages > hist_each ? per_pages - hist_each : 0;

    if (mix_prefix_shared && c.prefix_shared_tokens) {
        const u64 shared = ceil_div(c.prefix_shared_tokens, k::PAGE_TOKENS);
        const u64 unique = hist_each > shared ? hist_each - shared : 0;
        s.history_pages = add(shared, mul(unique, c.sessions, "hist"), "hist");
    } else {
        s.history_pages = mul(hist_each, c.sessions, "hist");
    }
    s.generation_pages = mul(gen_each, c.sessions, "gen");

    const u64 used = mul(per_tokens, c.sessions, "tok");
    const u64 held = mul(mul(per_pages, c.sessions, "ptok"), k::PAGE_TOKENS, "ptok");
    s.tokens_live = used;
    s.fragmentation_tokens = held > used ? held - used : 0;

    if (c.spec_drafts) {
        const u64 drafts = std::min<u64>(c.spec_drafts, k::SPEC_MAX_DRAFTS);
        const u64 span = 1 + (drafts + k::WINDOW - 1)/k::WINDOW;
        s.speculative_pages = mul(span, c.sessions, "spec");
        s.rollback_pinned_pages = c.sessions;
    }
    if (c.cold_prefill_extra && c.cold_prefill_tokens)
        s.cold_prefill_pages = mul(ceil_div(c.cold_prefill_tokens, k::PAGE_TOKENS),
                                   c.cold_prefill_extra, "cold");
    s.total_pages = add(add(add(s.history_pages, s.generation_pages, "kv"),
                            add(s.speculative_pages, s.checkpoint_pinned_pages, "kv"), "kv"),
                        s.cold_prefill_pages, "kv");
    return s;
}

void build_kv_terms(const Config &c, Ledger &L, const KvShape &kv,
                    std::vector<std::string> &manifest) {
    auto pages_bytes = [&](u64 p) { return mul(p, k::KV_PAGE_BYTES, "kvb"); };
    L.add("kv.history", "kv_occupancy", pages_bytes(kv.history_pages), K_PFX " ensure_pages",
          std::to_string(kv.history_pages) + " pages, private histories, no sharing",
          0, Kind::Info);
    manifest.push_back("kv.history");
    L.add("kv.generation", "kv_occupancy", pages_bytes(kv.generation_pages),
          K_PFX " ensure_pages", std::to_string(kv.generation_pages) + " pages", 0, Kind::Info);
    manifest.push_back("kv.generation");
    L.add("kv.fragmented_page", "kv_occupancy",
          mul(kv.fragmentation_tokens, k::KV_PAGE_BYTES/k::PAGE_TOKENS, "frag"),
          K_PFX " page-granular allocation",
          std::to_string(kv.fragmentation_tokens) +
          " unused token slots inside counted pages; the control plane floors tokens/128",
          0, Kind::Info);
    manifest.push_back("kv.fragmented_page");
    L.add("kv.speculative_transient", "kv_occupancy", pages_bytes(kv.speculative_pages),
          K_RT " SpecPages::original",
          std::to_string(kv.speculative_pages) +
          " pages allocated by a verify step beyond the committed prefix", 0, Kind::Info);
    manifest.push_back("kv.speculative_transient");
    L.add("kv.rollback_pinned", "kv_occupancy", pages_bytes(kv.rollback_pinned_pages),
          "G core/src/schedule.rs spec_page_rollback_first",
          "pages rollback can never free; already inside kv.history+kv.generation",
          0, Kind::Info);
    manifest.push_back("kv.rollback_pinned");
    L.add("kv.checkpoint_pinned", "kv_occupancy", pages_bytes(kv.checkpoint_pinned_pages),
          K_PFX " pin_prefix", "0 extra while the owning sequence is live", 0, Kind::Info);
    manifest.push_back("kv.checkpoint_pinned");
    L.add("kv.cold_prefill_overlap", "kv_occupancy", pages_bytes(kv.cold_prefill_pages),
          K_PFX " ensure_pages", std::to_string(kv.cold_prefill_pages) +
          " pages for cold prefills admitted concurrently with decode", 0, Kind::Info);
    manifest.push_back("kv.cold_prefill_overlap");
    (void)c;
}

void build_host(const Config &c, Ledger &L, std::vector<std::string> &manifest) {
    L.add("host_plan_buffers", "host", k::MAX_PLAN_WORDS*4 + 3*k::VOCAB*4,
          K_ENG " workspace_init reserves",
          "plan_words_buf plus p_raw/probs/residual");
    manifest.push_back("host_plan_buffers");
    const u64 hist = c.suffix_index ? 3*k::TOKEN_HISTORY_CAP*4 : k::TOKEN_HISTORY_CAP*4;
    L.add("host_seq_state", "host",
          mul(add(hist, k::PAGE_TABLE_STRIDE*4, "seq"), c.sessions, "seqstate"),
          K_SPEC " TokenHistory::grow + " K_ENG " SeqState::pages",
          "per live sequence: token ring, suffix index, host page table");
    manifest.push_back("host_seq_state");
    if (c.snapshots) {
        L.add("snapshot_stage", "host", k::SNAPSHOT_STAGE_BYTES, K_SNAP " capacity = 32u<<20",
              "one hipHostMalloc staging buffer per snapshot Core");
        manifest.push_back("snapshot_stage");
    }
    if (c.vision) {
        L.add("vision_scratch", "device_aux", k::VISION_SCRATCH_BYTES,
              "W runtime/src/vision.cpp vision_scratch", "vision path only", 0, Kind::Info, false);
        L.add("vision_cache", "device_aux",
              mul(c.vision_cache_slots, k::VISION_SLOT_BYTES, "vcache"),
              "W runtime/src/vision.cpp cache.data", "vision path only", 0, Kind::Info, false);
        manifest.push_back("vision_scratch");
    }
}

// ------------------------------------------------------------ control plane
struct Control {
    u64 kv_limit = 0, kv_used_live = 0, kv_used_published = 0, engram_used = 0;
    u64 user_quota = 0, per_user_need = 0;
    bool quota_blocks = false;
    u64 runtime_pool_bytes = 0;
    bool control_exceeds_runtime_pool = false;
};

Control control_model(const Config &c) {
    Control m;
    m.engram_used = 0; // reserve_engram_hot_cache has no production caller
    m.kv_limit = c.node_budget;
    m.kv_limit = m.kv_limit > c.backbone ? m.kv_limit - c.backbone : 0;
    m.kv_limit = m.kv_limit > c.drafter ? m.kv_limit - c.drafter : 0;
    m.kv_limit = m.kv_limit > m.engram_used ? m.kv_limit - m.engram_used : 0;
    m.kv_used_live = mul(g::ACTIVE_SEQ_STATE, c.sessions, "cp_live");
    const u64 pages = ceil_div(c.input_tokens, g::PAGE_TOKENS);
    m.kv_used_published = c.prefix_cache
        ? add(m.kv_used_live,
              mul(add(g::CHECKPOINT_BYTES, mul(pages, g::PAGE_PAYLOAD, "cp_pages"), "cp_ckpt"),
                  c.sessions, "cp_pub"), "cp_pub")
        : m.kv_used_live;
    m.user_quota = c.user_quota ? c.user_quota : std::max<u64>(m.kv_limit/4, 1);
    m.per_user_need = add(g::CHECKPOINT_BYTES, mul(pages, g::PAGE_PAYLOAD, "cp_need"), "cp_need");
    m.quota_blocks = m.per_user_need > m.user_quota;
    const u64 usable = std::min<u64>(k::KV_PAGE_SLOTS, c.kv_pool_bytes/k::KV_PAGE_BYTES);
    m.runtime_pool_bytes = mul(usable, k::KV_PAGE_BYTES, "pool");
    m.control_exceeds_runtime_pool = c.node_budget && m.kv_limit > m.runtime_pool_bytes;
    return m;
}

// ---------------------------------------------------------------- blocking
struct Block { std::string id, why, where; };
std::vector<Block> unsupported(const Config &c) {
    std::vector<Block> b;
    if (c.ranks != k::WORLD_SIZE)
        b.push_back({"ranks", "world_size must be exactly 3", K_ENGINEH " HM_ENGINE_WORLD_SIZE"});
    if (c.sessions == 0 || c.sessions > k::MAX_SEQ_SLOTS)
        b.push_back({"sessions", "0 < sessions <= 256 sequence slots", K_ENG " seq_lookup"});
    if (c.sessions > k::SPEC_SLOTS)
        b.push_back({"spec_slots", "sessions exceed kSpecSlots", K_RT " kSpecSlots"});
    if (c.input_tokens == 0)
        b.push_back({"input_tokens", "must be positive", "shape"});
    if (add(c.input_tokens, c.gen_tokens, "ctx") > k::CONTEXT_MAX)
        b.push_back({"context", "input + generation exceeds HM_CONTEXT_MAX",
                     K_ENG " step_plan_build E_CAPACITY"});
    if (c.max_context_tokens != 262144 && c.max_context_tokens != 524288 &&
        c.max_context_tokens != 1048576)
        b.push_back({"max_context_tokens", "must be 262144, 524288 or 1048576",
                     G_MAIN " parse_context_env"});
    if (c.input_tokens > c.max_context_tokens)
        b.push_back({"control_context", "input exceeds HALOMESH_MAX_CONTEXT_TOKENS",
                     G_MAIN " parse_context_env"});
    if (c.input_tokens % k::WINDOW != 0)
        b.push_back({"prefix_target", "prefix attach target must be a multiple of 128",
                     K_PFX " PrefixRequest::valid"});
    if (c.kv_pool_bytes < k::KV_PAGE_BYTES)
        b.push_back({"kv_pool_bytes", "below one KV page", K_ENG " workspace_init"});
    if (c.spec_drafts > k::SPEC_MAX_DRAFTS)
        b.push_back({"spec_drafts", "exceeds kSpecMaxDrafts", K_ENG " E_CAPACITY"});
    if (c.spec_drafts) {
        if (mul(c.sessions, c.spec_drafts, "sd") > k::SPEC_MAX_DRAFTS)
            b.push_back({"spec_drafts_total", "sessions x drafts exceeds kSpecMaxDrafts",
                         K_ENG " E_CAPACITY"});
        if (mul(c.sessions, add(c.spec_drafts, 1, "sr"), "sr") > k::SPEC_BATCH_ROWS)
            b.push_back({"spec_rows", "verify rows exceed kSpecBatchRows",
                         K_ENG " plan.spec_verify E_CAPACITY"});
        if (c.drafter_kind == "none")
            b.push_back({"spec_without_drafter", "speculation needs a drafter", "shape"});
    }
    if (c.drafter_kind != "mtp" && c.drafter_kind != "dfly" &&
        c.drafter_kind != "dspine2" && c.drafter_kind != "none")
        b.push_back({"drafter_kind", "must be mtp, dfly, dspine2 or none", "shape"});
    // The fault injection deliberately needs a shared prefix to mix counts
    // with, so this one guard is bypassed for that injection only.
    if (c.prefix_shared_tokens && !c.inject_mix_prefix_shared)
        b.push_back({"prefix_shared_tokens",
                     "the assignment requires private, unshared histories", "shape"});
    if (c.node_budget && add(c.backbone, c.drafter, "nb") > c.node_budget)
        b.push_back({"node_budget", "backbone + drafter exceeds node_budget",
                     G_PFX " MemoryBudget::new"});
    if (c.cold_prefill_extra && c.cold_prefill_tokens == 0)
        b.push_back({"cold_prefill_tokens", "cold prefill overlap needs a token count", "shape"});
    if (c.input_tokens % g::PAGE_TOKENS != 0)
        b.push_back({"control_pages", "the control plane floors tokens/128 and would drop the tail page",
                     G_PFX " insert_checkpoint_with_images"});
    return b;
}

// ------------------------------------------------------------------ output
std::string human(u64 v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%llu", (unsigned long long)v);
    return buf;
}
std::string gib(u64 v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.3f", double(v)/1073741824.0);
    return buf;
}
const char *kind_name(Kind k) {
    return k == Kind::Resident ? "resident" : (k == Kind::Reserve ? "reserve" : "info");
}

int emit_json(const Config &c, const Ledger &L, const KvShape &kv, const Control &cp,
              const std::vector<std::string> &manifest, const std::vector<std::string> &errors,
              u64 resident, u64 reserve, u64 control_total, u64 gen_max, bool complete) {
    FILE *f = c.json_path.empty() ? stdout : std::fopen(c.json_path.c_str(), "w");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", c.json_path.c_str()); return 1; }
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"complete\": %s,\n", complete ? "true" : "false");
    std::fprintf(f, "  \"sessions\": %llu,\n", (unsigned long long)c.sessions);
    std::fprintf(f, "  \"input_tokens\": %llu,\n", (unsigned long long)c.input_tokens);
    std::fprintf(f, "  \"gen_tokens\": %llu,\n", (unsigned long long)c.gen_tokens);
    std::fprintf(f, "  \"gen_tokens_max_fit\": %llu,\n", (unsigned long long)gen_max);
    std::fprintf(f, "  \"ranks\": %llu,\n", (unsigned long long)c.ranks);
    std::fprintf(f, "  \"drafter_kind\": \"%s\",\n", c.drafter_kind.c_str());
    std::fprintf(f, "  \"kv_pool_bytes\": %llu,\n", (unsigned long long)c.kv_pool_bytes);
    std::fprintf(f, "  \"resident_bytes_per_rank\": %llu,\n", (unsigned long long)resident);
    std::fprintf(f, "  \"reserve_bytes_per_rank\": %llu,\n", (unsigned long long)reserve);
    std::fprintf(f, "  \"control_plane_total_bytes\": %llu,\n", (unsigned long long)control_total);
    std::fprintf(f, "  \"kv_pages\": {\"history\": %llu, \"generation\": %llu, "
                    "\"speculative_transient\": %llu, \"checkpoint_pinned\": %llu, "
                    "\"cold_prefill_overlap\": %llu, \"total\": %llu, "
                    "\"fragmentation_tokens\": %llu, \"rollback_pinned\": %llu},\n",
                 (unsigned long long)kv.history_pages, (unsigned long long)kv.generation_pages,
                 (unsigned long long)kv.speculative_pages,
                 (unsigned long long)kv.checkpoint_pinned_pages,
                 (unsigned long long)kv.cold_prefill_pages, (unsigned long long)kv.total_pages,
                 (unsigned long long)kv.fragmentation_tokens,
                 (unsigned long long)kv.rollback_pinned_pages);
    std::fprintf(f, "  \"control_plane\": {\"kv_limit\": %llu, \"kv_used_while_live\": %llu, "
                    "\"kv_used_after_publish\": %llu, \"engram_used\": %llu, "
                    "\"user_quota\": %llu, \"per_user_need\": %llu, \"quota_blocks\": %s, "
                    "\"runtime_pool_bytes\": %llu, \"control_exceeds_runtime_pool\": %s},\n",
                 (unsigned long long)cp.kv_limit, (unsigned long long)cp.kv_used_live,
                 (unsigned long long)cp.kv_used_published, (unsigned long long)cp.engram_used,
                 (unsigned long long)cp.user_quota, (unsigned long long)cp.per_user_need,
                 cp.quota_blocks ? "true" : "false",
                 (unsigned long long)cp.runtime_pool_bytes,
                 cp.control_exceeds_runtime_pool ? "true" : "false");
    std::fprintf(f, "  \"terms\": [\n");
    for (size_t i = 0; i < L.terms.size(); ++i) {
        const auto &t = L.terms[i];
        std::fprintf(f, "    {\"id\": \"%s\", \"group\": \"%s\", \"kind\": \"%s\", \"bytes\": %llu, "
                        "\"control_accounted\": %llu, \"required\": %s, \"where\": \"%s\", "
                        "\"note\": \"%s\"}%s\n",
                     t.id.c_str(), t.group.c_str(), kind_name(t.kind),
                     (unsigned long long)t.bytes, (unsigned long long)t.control,
                     t.required ? "true" : "false", t.where.c_str(), t.note.c_str(),
                     i + 1 == L.terms.size() ? "" : ",");
    }
    std::fprintf(f, "  ],\n  \"manifest\": [");
    for (size_t i = 0; i < manifest.size(); ++i)
        std::fprintf(f, "%s\"%s\"", i ? ", " : "", manifest[i].c_str());
    std::fprintf(f, "],\n  \"errors\": [");
    for (size_t i = 0; i < errors.size(); ++i)
        std::fprintf(f, "%s\"%s\"", i ? ", " : "", errors[i].c_str());
    std::fprintf(f, "]\n}\n");
    if (f != stdout) std::fclose(f);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *n) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", n); std::exit(2); }
            return argv[++i];
        };
        auto u = [&](const char *n) { return std::strtoull(need(n).c_str(), nullptr, 0); };
        auto b = [&](const char *n) { std::string v = need(n); return v == "1" || v == "true"; };
        if (a == "--sessions") c.sessions = u("--sessions");
        else if (a == "--input-tokens") c.input_tokens = u("--input-tokens");
        else if (a == "--gen-tokens") c.gen_tokens = u("--gen-tokens");
        else if (a == "--ranks") c.ranks = u("--ranks");
        else if (a == "--node-budget") c.node_budget = u("--node-budget");
        else if (a == "--backbone") c.backbone = u("--backbone");
        else if (a == "--drafter") c.drafter = u("--drafter");
        else if (a == "--kv-pool-bytes") c.kv_pool_bytes = u("--kv-pool-bytes");
        else if (a == "--engram-hot-bytes") c.engram_hot_bytes = u("--engram-hot-bytes");
        else if (a == "--engram-pin-rows") c.engram_pin_rows = u("--engram-pin-rows");
        else if (a == "--max-context-tokens") c.max_context_tokens = u("--max-context-tokens");
        else if (a == "--prefix-shared-tokens") c.prefix_shared_tokens = u("--prefix-shared-tokens");
        else if (a == "--cold-prefill-extra") c.cold_prefill_extra = u("--cold-prefill-extra");
        else if (a == "--cold-prefill-tokens") c.cold_prefill_tokens = u("--cold-prefill-tokens");
        else if (a == "--spec-drafts") c.spec_drafts = u("--spec-drafts");
        else if (a == "--dfly-kv-pages") c.dfly_kv_pages = u("--dfly-kv-pages");
        else if (a == "--dspine2-tail-inter") c.dspine2_tail_inter = u("--dspine2-tail-inter");
        else if (a == "--reserve-bytes") c.reserve_bytes = u("--reserve-bytes");
        else if (a == "--user-quota") c.user_quota = u("--user-quota");
        else if (a == "--dfly-layers") c.dfly_layers = u("--dfly-layers");
        else if (a == "--dspine2-layers") c.dspine2_layers = u("--dspine2-layers");
        else if (a == "--mtp-layers-loaded") c.mtp_layers_loaded = u("--mtp-layers-loaded");
        else if (a == "--vision-cache-slots") c.vision_cache_slots = u("--vision-cache-slots");
        else if (a == "--drafter-kind") c.drafter_kind = need("--drafter-kind");
        else if (a == "--pingpong") c.pingpong = b("--pingpong");
        else if (a == "--hip-graphs") c.hip_graphs = b("--hip-graphs");
        else if (a == "--cp-graph") c.cp_graph = b("--cp-graph");
        else if (a == "--gpu-spin-sync") c.gpu_spin_sync = b("--gpu-spin-sync");
        else if (a == "--rdma-zerocopy") c.rdma_zero_copy = b("--rdma-zerocopy");
        else if (a == "--engram-allgather") c.engram_allgather = b("--engram-allgather");
        else if (a == "--suffix-index") c.suffix_index = b("--suffix-index");
        else if (a == "--snapshots") c.snapshots = b("--snapshots");
        else if (a == "--vision") c.vision = b("--vision");
        else if (a == "--u2-descriptors") c.u2_descriptors = b("--u2-descriptors");
        else if (a == "--publish-checkpoints") c.publish_checkpoints = b("--publish-checkpoints");
        else if (a == "--prefix-cache") c.prefix_cache = b("--prefix-cache");
        else if (a == "--inject") {
            std::string v = need("--inject");
            if (v == "mix-prefix-shared") c.inject_mix_prefix_shared = true;
            else if (v.rfind("drop:", 0) == 0) c.inject_drop = v.substr(5);
            else { std::fprintf(stderr, "unknown injection %s\n", v.c_str()); return 2; }
        }
        else if (a == "--json") c.json_path = need("--json");
        else if (a == "--table") c.table = true;
        else if (a == "--selftest") c.selftest = true;
        else if (a == "--constants") c.dump_constants = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }

    if (c.dump_constants) {
        struct C { const char *name; u64 v; const char *where; const char *hint = ""; };
        const C tab[] = {
            {"HM_KV_PAGE_BYTES", k::KV_PAGE_BYTES, K_KERNELS},
            {"HM_KV_PAGE_SLOTS", k::KV_PAGE_SLOTS, K_ENGINEH},
            {"HM_CONTEXT_MAX", k::CONTEXT_MAX, K_KERNELS},
            {"HM_PAGE_TOKENS", k::PAGE_TOKENS, K_KERNELS},
            {"HM_PAGE_ROWS", k::PAGE_ROWS, K_KERNELS},
            {"HM_LATENT_BYTES", k::LATENT_BYTES, K_KERNELS},
            {"HM_KEY_BYTES", k::KEY_BYTES, K_KERNELS},
            {"HM_PAGE_KEY_OFFSET", k::PAGE_KEY_OFFSET, K_KERNELS},
            {"HM_KV_BYTES", k::KV_GROUP_BYTES, K_KERNELS},
            {"HM_GROUP_BYTES", k::GROUP_BYTES, K_KERNELS},
            {"HM_WINDOW_BYTES", k::WINDOW_BYTES, K_KERNELS},
            {"HM_STEP_MAX_SLOTS", k::STEP_MAX_SLOTS, K_ENGINEH},
            {"HM_STEP_PREFILL_RING_TOKENS", k::PREFILL_RING, K_ENGINEH},
            {"HM_ENGINE_WORLD_SIZE", k::WORLD_SIZE, K_ENGINEH},
            {"HM_ENGRAM_ROW_SLOT_BYTES", k::ENGRAM_ROW_SLOT, K_TRANSPORT},
            {"HM_RDMA_MAX_PAYLOAD_BYTES", k::RDMA_MAX_PAYLOAD, K_TRANSPORT},
            {"HM_RDMA_RING_DEPTH", k::RDMA_RING_DEPTH, K_TRANSPORT},
            {"HM_RDMA_LINKS", k::RDMA_LINKS, K_TRANSPORT},
            {"HM_RDMA_CONTROL_STEPS", k::RDMA_CTRL_STEPS, K_TRANSPORT},
            {"HM_RDMA_CONTROL_BYTES", k::RDMA_CTRL_BYTES, K_TRANSPORT},
            {"kHidden", k::HIDDEN, K_RT},
            {"kVocab", k::VOCAB, K_RT},
            {"kLayers", k::LAYERS, K_RT},
            {"kHeadDim", k::HEAD_DIM, K_RT},
            {"kKVDim", k::KV_DIM, K_RT},
            {"kQLora", k::Q_LORA, K_RT},
            {"kExperts", k::EXPERTS, K_RT},
            {"kTopK", k::TOP_K, K_RT},
            {"kMoeInter", k::MOE_INTER, K_RT},
            {"kWindow", k::WINDOW, K_RT},
            {"kIndexTopK", k::INDEX_TOPK, K_RT},
            {"kCandidateBlocks", k::CAND_BLOCKS, K_RT},
            {"kIndexDim", k::INDEX_DIM, K_RT},
            {"kMtpLayers", k::MTP_LAYERS, K_RT},
            {"kMtpExperts", k::MTP_EXPERTS, K_RT},
            {"kMtpTopK", k::MTP_TOPK, K_RT},
            {"kMtpBlock", k::MTP_BLOCK, K_RT},
            {"kDflyRows", k::DFLY_ROWS, K_RT},
            {"kDspine2Block", k::DSP2_BLOCK, K_RT},
            {"kDspine2Slots", k::DSP2_SLOTS, K_RT},
            {"kDspine2SpineDim", k::DSP2_SPINE, K_RT},
            {"kDspine2Pass1TopK", k::DSP2_P1TOPK, K_RT},
            {"kDspine2AuxLayers", k::DSP2_AUX, K_RT},
            {"kDspine2TailInter", k::DSP2_TAIL_INTER_DEFAULT, K_RT},
            {"kHcMult", k::HC_MULT, K_RT},
            {"kSpecBatchRows", k::SPEC_BATCH_ROWS, K_RT},
            {"kSpecMaxDrafts", k::SPEC_MAX_DRAFTS, K_RT},
            {"kMtpStages", k::MTP_STAGES, K_RT},
            {"kEngramChunkRows", k::ENGRAM_CHUNK_ROWS, K_RT},
            {"kEngramReserve", k::ENGRAM_RESERVE, K_RT},
            {"kTier1BytesPerRow", k::TIER1_BYTES_ROW, K_RT},
            {"kDedupChunkRows", k::DEDUP_CHUNK_ROWS, K_RT},
            {"kSeqPageTableTmpRows", k::SEQ_PT_TMP_ROWS, K_RT},
            {"kSpecQMaxHeadRows", k::SPEC_Q_MAX_HEAD_ROWS, K_RT},
            {"kSpecQSlabRows", k::SPEC_Q_SLAB_ROWS, K_RT},
            {"kPrefixSlots", k::PREFIX_SLOTS, K_RT},
            {"kTmpF32Bytes", k::TMP_F32_BYTES, K_RT},
            {"kTmpBf16Bytes", k::TMP_BF16_BYTES, K_RT},
            {"kIndexLogitsBytes", k::INDEX_LOGITS_BYTES, K_RT},
            {"kIndexScratchBytes", k::INDEX_SCRATCH_BYTES, K_RT},
            {"kVisionScratchBytes", k::VISION_SCRATCH_BYTES, K_RT},
            {"capacity", k::TOKEN_HISTORY_CAP, K_RT, "static constexpr uint32_t capacity"},
            {"kVisionChunk", 2048, K_RT},
            {"ACTIVE_WINDOW_RING_BYTES", g::ACTIVE_WINDOW_RING, G_PFX},
            {"kSpecCompMaxRows", k::SPEC_COMP_MAX_ROWS, K_RT},
            {"kMoeGroupedMaxRows", k::MOE_GROUPED_MAX_ROWS, K_RT},
            {"kAttnBatchRows", k::ATTN_BATCH_ROWS, K_RT},
            {"kMaxRows", k::MAX_ROWS, K_RT},
            {"kMaxSeqSlots", k::MAX_SEQ_SLOTS, K_RT},
            {"kSpecSlots", k::SPEC_SLOTS, K_RT},
            {"kPageTableStride", k::PAGE_TABLE_STRIDE, K_RT},
            {"kWkvWeightBytes", k::AG_WKV_W, K_AG},
            {"kWkvScaleBytes", k::AG_WKV_S, K_AG},
            {"kEmbedAllMaxBytes", k::AG_EMBED_ALL, K_AG},
            {"kPartialF32MaxBytes", k::AG_PARTIAL_F32, K_AG},
            {"PAGE_TOKENS", g::PAGE_TOKENS, G_PFX},
            {"PAGE_PAYLOAD_BYTES", g::PAGE_PAYLOAD, G_PFX},
            {"RING_STATE_BYTES", g::RING_STATE, G_PFX},
            {"RING_ALIGNMENT_BYTES", g::RING_ALIGN, G_PFX},
            {"COMPRESSOR_STATE_BYTES", g::COMPRESSOR_STATE, G_PFX},
            {"CHECKPOINT_BYTES", g::CHECKPOINT_BYTES, G_PFX},
            {"ACTIVE_SEQ_STATE_BYTES", g::ACTIVE_SEQ_STATE, G_SCHED},
            {"DEFAULT_MAX_SEQS", g::DEFAULT_MAX_SEQS, G_SCHED},
            {"MAX_VERIFY_TOKENS_PER_SLOT", g::MAX_VERIFY_PER_SLOT, G_SCHED},
            {"MAX_VERIFY_TOKENS_PER_BATCH", g::MAX_VERIFY_PER_BATCH, G_SCHED},
        };
        for (const auto &e : tab)
            std::printf("%s\t%llu\t%s\t%s\n", e.name, (unsigned long long)e.v, e.where,
                        e.hint);
        return 0;
    }

    if (c.selftest) {
        int bad = 0;
        auto chk = [&](bool ok, const char *what) {
            if (!ok) { std::fprintf(stderr, "SELFTEST FAIL %s\n", what); ++bad; }
        };
        chk(k::PAGE_ROWS*k::LATENT_BYTES == k::PAGE_KEY_OFFSET, "page rows * latent == key offset");
        chk(k::PAGE_KEY_OFFSET + k::PAGE_ROWS*k::KEY_BYTES == k::KV_PAGE_BYTES, "page bytes");
        chk((4ull<<30)/k::KV_PAGE_BYTES == k::KV_PAGE_SLOTS, "page slots == floor(4GiB/page)");
        chk(3*(k::KV_GROUP_BYTES/2) + k::KV_GROUP_BYTES == 890, "890 B/token");
        chk(k::KV_PAGE_BYTES/k::PAGE_TOKENS == 890, "page bytes / page tokens == 890");
        chk(k::PAGE_TABLE_STRIDE == 8192, "page table stride");
        chk(k::SPEC_SNAP_BYTES <= 25ull*1024*1024, "spec_snap <= 25 MiB");
        chk(2*k::ENGRAM_KV_BYTES <= k::TMP_F32_BYTES, "engram kv fits tmp_f32");
        chk(2*k::ENGRAM_KV_BYTES <= k::RDMA_PAYLOAD_RT, "engram kv fits rdma payload");
        chk(k::RDMA_PAYLOAD_RT <= k::RDMA_MAX_PAYLOAD, "rdma payload cap");
        chk(k::RDMA_PAYLOAD_RT % 4096 == 0, "rdma payload page aligned");
        chk(k::ATTN_BATCH_ROWS + (k::WINDOW-1+k::INDEX_TOPK) <= k::ATTN_BATCH_WIDTH, "attn width");
        chk(g::RING_STATE == k::SPEC_SNAP_WIN_BYTES, "control ring == runtime window ring");
        chk(g::COMPRESSOR_STATE == k::SPEC_SNAP_COMP_BYTES, "compressor state matches");
        chk(g::PAGE_PAYLOAD == k::KV_PAGE_BYTES, "control page payload matches runtime");
        chk(g::PAGE_TOKENS == k::PAGE_TOKENS, "control page tokens match");
        chk(g::ACTIVE_SEQ_STATE == g::CHECKPOINT_BYTES, "active seq state == checkpoint bytes");
        chk(g::ACTIVE_WINDOW_RING == 2705326, "active window ring bytes");
        chk(g::CHECKPOINT_BYTES == 2729902, "checkpoint bytes");
        chk(schedule_bytes(16) == 9296, "DecodeSchedule<16> size");
        chk(schedule_bytes(64) == 135440, "DecodeSchedule<64> size");
        chk(tile_capacity(4096,384) == 1152, "tile capacity for the grouped maximum");
        chk(moe_grouped_scratch_bytes(4096,5120,768,384) == 298579460, "grouped scratch bytes");
        chk(moe_dedup_scratch_bytes(64,5120,768,384,6) == 6150416, "target dedup scratch");
        chk(moe_dedup_scratch_bytes(64,5120,768,128,3) == 3870992, "draft dedup scratch");
        chk(moe_grouped_scratch_bytes(0,32,32,6) == 0, "grouped rejects m=0");
        chk(moe_dedup_scratch_bytes(65,5120,768,384,6) == 0, "dedup rejects m>64");
        chk(((k::RDMA_PAYLOAD_RT + 4095) & ~u64(4095)) == k::RDMA_PAYLOAD_RT, "rdma stride");
        chk(k::AG_EMBED_ALL == 3145728, "v8 embed all bytes");
        chk(k::AG_PARTIAL_F32 == 26214400, "v8 partial f32 bytes");
        chk(k::AG_WKV_W == 52428800 && k::AG_WKV_S == 51200, "v8 wkv bytes");
        std::printf("selftest: %s (%d failures)\n", bad ? "FAIL" : "ok", bad);
        return bad ? 1 : 0;
    }

    const auto blocks = unsupported(c);
    if (!blocks.empty()) {
        std::fprintf(stderr, "BLOCKED: unsupported shape, no reconciliation produced\n");
        for (const auto &b : blocks)
            std::fprintf(stderr, "  %-22s %s  [%s]\n", b.id.c_str(), b.why.c_str(), b.where.c_str());
        return 2;
    }

    Ledger L;
    std::vector<std::string> manifest;
    Arena A;
    build_workspace(c, L, A, manifest);
    build_rdma(c, L, manifest);
    build_engram(c, L, manifest);
    build_host(c, L, manifest);
    const bool operator_inputs = c.node_budget != 0;
    L.add("weights_backbone", "weights", c.backbone, G_MAIN " HALOMESH_BACKBONE_BYTES",
          operator_inputs ? "operator input, no model payload read"
                          : "UNSET: operator input required, no model payload read", c.backbone);
    L.add("weights_drafter", "weights", c.drafter, G_MAIN " HALOMESH_DRAFTER_BYTES",
          operator_inputs ? "operator input, no model payload read"
                          : "UNSET: operator input required, no model payload read", c.drafter);
    manifest.push_back("weights_backbone");
    manifest.push_back("weights_drafter");
    if (c.reserve_bytes)
        L.add("operator_reserve", "reserve", c.reserve_bytes, "operator input",
              "additional headroom beyond kEngramReserve", 0, Kind::Reserve);

    const KvShape kv = kv_shape(c, c.inject_mix_prefix_shared);
    build_kv_terms(c, L, kv, manifest);

    if (!c.inject_drop.empty()) {
        bool found = false;
        for (auto it = L.terms.begin(); it != L.terms.end(); ++it)
            if (it->id == c.inject_drop) { L.terms.erase(it); found = true; break; }
        if (!found) {
            std::fprintf(stderr, "injection target %s not present\n", c.inject_drop.c_str());
            return 2;
        }
    }

    const Control cp = control_model(c);

    u64 resident = 0, reserve = 0, control_total = 0;
    for (const auto &t : L.terms) {
        if (t.kind == Kind::Resident) resident = add(resident, t.bytes, "resident");
        else if (t.kind == Kind::Reserve) reserve = add(reserve, t.bytes, "reserve");
        control_total = add(control_total, t.control, "control");
    }

    std::vector<std::string> errors;
    u64 recount = 0;
    for (const auto &t : L.terms)
        if (t.kind == Kind::Resident) recount = add(recount, t.bytes, "recount");
    if (recount != resident)
        errors.push_back("ledger sum mismatch: accumulator " + human(resident) +
                         " vs independent recount " + human(recount));
    for (const auto &id : manifest)
        if (!L.find(id)) errors.push_back("missing required allocation: " + id);
    {
        std::map<std::string,int> seen;
        for (const auto &t : L.terms)
            if (++seen[t.id] > 1) errors.push_back("duplicate term id: " + t.id);
    }
    // The itemised arena regions must reconstruct the single hipMalloc arena.
    {
        u64 regions = 0;
        for (const auto &t : L.terms)
            if (t.group == "workspace_region") regions = add(regions, t.bytes, "regions");
        const Term *arena = L.find("workspace_arena");
        if (arena && regions != arena->bytes)
            errors.push_back("arena itemisation mismatch: regions sum " + human(regions) +
                             " vs workspace_arena " + human(arena->bytes));
    }
    {
        const u64 expect_hist = mul(ceil_div(c.input_tokens, k::PAGE_TOKENS), c.sessions, "eh");
        if (kv.history_pages != expect_hist)
            errors.push_back("history pages " + human(kv.history_pages) +
                             " != private-history expectation " + human(expect_hist) +
                             " (full and prefix-shared counts were mixed)");
        const u64 expect_total = add(add(expect_hist, kv.generation_pages, "et"),
                                     add(add(kv.speculative_pages, kv.checkpoint_pinned_pages, "et"),
                                         kv.cold_prefill_pages, "et"), "et");
        if (kv.total_pages != expect_total)
            errors.push_back("kv page subtotal mismatch: " + human(kv.total_pages) +
                             " vs " + human(expect_total));
    }
    const u64 usable_pages = std::min<u64>(k::KV_PAGE_SLOTS, c.kv_pool_bytes/k::KV_PAGE_BYTES);
    if (kv.total_pages > usable_pages)
        errors.push_back("KV pool exhausted: " + human(kv.total_pages) + " live pages > " +
                         human(usable_pages) + " usable pages (runtime returns E_CAPACITY)");
    if (g_ovf.hit) errors.push_back("u64 overflow at " + g_ovf.where);

    u64 gen_max = 0;
    {
        const u64 fixed = add(add(kv.history_pages, kv.speculative_pages, "gm"),
                              add(kv.checkpoint_pinned_pages, kv.cold_prefill_pages, "gm"), "gm");
        if (usable_pages > fixed) {
            gen_max = (usable_pages - fixed)/c.sessions*k::PAGE_TOKENS;
            const u64 ctx_room = k::CONTEXT_MAX - c.input_tokens;
            if (gen_max > ctx_room) gen_max = ctx_room;
            if (c.max_context_tokens >= c.input_tokens) {
                const u64 cp_room = c.max_context_tokens - c.input_tokens;
                if (gen_max > cp_room) gen_max = cp_room;
            }
        }
    }

    const bool complete = operator_inputs;
    if (!complete)
        std::fprintf(stderr,
                     "INCOMPLETE: HALOMESH_NODE_BUDGET_BYTES/BACKBONE/DRAFTER unset; "
                     "the runtime-side reconciliation is exact, the node total is not\n");

    if (c.table) {
        std::printf("== B5 per-rank memory reconciliation ==\n");
        std::printf("shape: %llu sessions x %llu input tokens (+%llu gen), %llu ranks, drafter=%s\n",
                    (unsigned long long)c.sessions, (unsigned long long)c.input_tokens,
                    (unsigned long long)c.gen_tokens, (unsigned long long)c.ranks,
                    c.drafter_kind.c_str());
        std::printf("kv_pool_bytes=%llu usable_pages=%llu (hard cap HM_KV_PAGE_SLOTS=%llu)\n",
                    (unsigned long long)c.kv_pool_bytes, (unsigned long long)usable_pages,
                    (unsigned long long)k::KV_PAGE_SLOTS);
        std::printf("\n-- KV page occupancy (page = %llu B = 128 tokens = 890 B/token) --\n",
                    (unsigned long long)k::KV_PAGE_BYTES);
        std::printf("  history                %10llu\n", (unsigned long long)kv.history_pages);
        std::printf("  generation             %10llu\n", (unsigned long long)kv.generation_pages);
        std::printf("  speculative transient  %10llu\n", (unsigned long long)kv.speculative_pages);
        std::printf("  checkpoint pinned      %10llu\n", (unsigned long long)kv.checkpoint_pinned_pages);
        std::printf("  cold prefill overlap   %10llu\n", (unsigned long long)kv.cold_prefill_pages);
        std::printf("  TOTAL                  %10llu  of %llu usable\n",
                    (unsigned long long)kv.total_pages, (unsigned long long)usable_pages);
        std::printf("  fragmentation waste    %10llu tokens (inside the counted pages)\n",
                    (unsigned long long)kv.fragmentation_tokens);
        std::printf("  rollback-pinned pages  %10llu (subset, never additive)\n",
                    (unsigned long long)kv.rollback_pinned_pages);
        std::printf("  max generation tokens per session that still fits: %llu\n",
                    (unsigned long long)gen_max);
        std::printf("\n-- resident ledger --\n");
        std::printf("%-28s %-16s %18s %10s  %s\n", "id", "group", "bytes", "GiB", "where");
        for (const auto &t : L.terms) {
            if (t.kind != Kind::Resident) continue;
            std::printf("%-28s %-16s %18llu %10s  %s\n", t.id.c_str(), t.group.c_str(),
                        (unsigned long long)t.bytes, gib(t.bytes).c_str(), t.where.c_str());
        }
        std::printf("\n-- required reserve (headroom, not resident) --\n");
        for (const auto &t : L.terms)
            if (t.kind == Kind::Reserve)
                std::printf("%-28s %18llu %10s  %s\n", t.id.c_str(),
                            (unsigned long long)t.bytes, gib(t.bytes).c_str(), t.where.c_str());
        std::printf("\nresident per rank          %18llu %10s GiB\n",
                    (unsigned long long)resident, gib(resident).c_str());
        std::printf("required reserve           %18llu %10s GiB\n",
                    (unsigned long long)reserve, gib(reserve).c_str());
        const u64 need = add(resident, reserve, "tot");
        std::printf("resident + reserve         %18llu %10s GiB\n",
                    (unsigned long long)need, gib(need).c_str());
        std::printf("control plane accounted    %18llu %10s GiB\n",
                    (unsigned long long)control_total, gib(control_total).c_str());
        std::printf("unaccounted by control     %18llu %10s GiB\n",
                    (unsigned long long)(resident > control_total ? resident - control_total : 0),
                    gib(resident > control_total ? resident - control_total : 0).c_str());
        std::printf("\n-- control plane model --\n");
        std::printf("  kv_limit               %18llu\n", (unsigned long long)cp.kv_limit);
        std::printf("  runtime KV pool bytes  %18llu  control_exceeds_runtime=%s\n",
                    (unsigned long long)cp.runtime_pool_bytes,
                    cp.control_exceeds_runtime_pool ? "yes" : "no");
        std::printf("  kv_used while live     %18llu  (ACTIVE_SEQ_STATE x sessions only)\n",
                    (unsigned long long)cp.kv_used_live);
        std::printf("  kv_used after publish  %18llu\n", (unsigned long long)cp.kv_used_published);
        std::printf("  engram_used            %18llu  (never reserved in production)\n",
                    (unsigned long long)cp.engram_used);
        std::printf("  user_quota             %18llu  per_user_need %llu  blocks=%s\n",
                    (unsigned long long)cp.user_quota, (unsigned long long)cp.per_user_need,
                    cp.quota_blocks ? "yes" : "no");
        std::printf("\n-- checks --\n");
        if (errors.empty()) std::printf("  all checks passed\n");
        for (const auto &e : errors) std::printf("  FAIL %s\n", e.c_str());
    }

    emit_json(c, L, kv, cp, manifest, errors, resident, reserve, control_total, gen_max, complete);

    if (!errors.empty()) {
        std::fprintf(stderr, "RECONCILIATION FAILED (%zu checks)\n", errors.size());
        for (const auto &e : errors) std::fprintf(stderr, "  %s\n", e.c_str());
        return 1;
    }
    return 0;
}
