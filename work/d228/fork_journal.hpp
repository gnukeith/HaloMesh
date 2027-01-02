// D228 host-verification helper: one fork -> two children state transaction
// using V's actual spec_snap offsets and synthetic word generators.
// Read-only transcription of V geometry (runtime_internal.hpp,
// include/halomesh_kernels.h, hip/pages.hpp). No device or weight code.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace hm::fork {

constexpr uint32_t kLayers = 40;
constexpr uint32_t kWindow = 128;
constexpr uint32_t kWindowBytes = 528;
constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kSpecMaxDrafts = 512;
constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1;
constexpr uint32_t kSpecSlots = 256;
constexpr uint32_t kKVDim = 512;
constexpr uint32_t kSpecCompMaxRows = 576;
constexpr int kPageTableStride = 8192;
constexpr uint32_t kContextMax = 1048576;
constexpr uint32_t kPageTokens = 128;
constexpr uint32_t kPageRows = 320;
constexpr uint32_t kLatentBytes = 288;
constexpr uint32_t kKeyBytes = 68;
constexpr uint32_t kKvRecordBytes = kLatentBytes + kKeyBytes;
constexpr uint32_t kPageKeyOffset = 92160;
constexpr uint32_t kKvPageBytes = 113920;
constexpr uint32_t kHybridMaxRows = 16;

constexpr size_t kSpecSnapWinBytes =
    size_t(kLayers) * kWindow * kWindowBytes;
constexpr size_t kJournalBytes =
    size_t(kLayers) * kSpecBatchRows * kWindowBytes;
constexpr size_t kSpecSnapCompBytes = size_t(3) * 4 * kKVDim * sizeof(float);
constexpr size_t kSpecSnapCompSaveOff =
    (kJournalBytes + kSpecSlots * kSpecSnapCompBytes + 255) & ~size_t(255);
constexpr size_t kSpecSnapBytes =
    kSpecSnapCompSaveOff + size_t(3) * 2 * kSpecCompMaxRows * kKVDim * sizeof(float);

// Reuse of V's reclaimed spec_comp_save region by the fork path.
constexpr size_t kForkRecordJournalOff = kSpecSnapCompSaveOff;
constexpr size_t kForkRecordJournalMax = 512u * 1024u;
constexpr size_t kForkChildStateOff = kForkRecordJournalOff + kForkRecordJournalMax;
constexpr size_t kForkChildStateBytes = kSpecSnapCompBytes;

constexpr uint32_t kSeqSlot = 3;
constexpr uint32_t kForkPlanSlot = 5;
constexpr uint32_t kInvalidPage = UINT32_MAX;

static_assert(kSpecSnapWinBytes == 2703360);
static_assert(kJournalBytes == 12165120);
static_assert(kSpecSnapCompBytes == 24576);
static_assert(kSpecSnapCompSaveOff == 18456576);
static_assert(kSpecSnapBytes == 25534464);
static_assert(kSpecSnapBytes <= size_t(25) * 1024 * 1024);
static_assert(kPageRows * kLatentBytes == kPageKeyOffset);
static_assert(kPageKeyOffset + kPageRows * kKeyBytes == kKvPageBytes);
static_assert(kKvRecordBytes == 356);
static_assert(kForkChildStateOff + 2 * kForkChildStateBytes <= kSpecSnapBytes);
// Supported R <= 16 spans at most 15 positions, hence at most 2 pages. Two
// child whole-page copies (COW rival) must fit the reclaimed region.
static_assert(2 * 2 * kKvPageBytes <= kForkRecordJournalMax);

inline constexpr size_t ring_local_off(uint32_t layer, uint32_t pos) {
    return (size_t(layer) * kWindow + (pos % kWindow)) * kWindowBytes;
}

inline constexpr size_t ring_global_off(uint32_t seq_slot, uint32_t layer, uint32_t pos) {
    return size_t(seq_slot) * kSpecSnapWinBytes + ring_local_off(layer, pos);
}

inline constexpr size_t journal_off(uint32_t layer, uint32_t row) {
    return (size_t(layer) * kSpecBatchRows + row) * kWindowBytes;
}

inline constexpr size_t comp_snap_off(uint32_t slot_index) {
    return kJournalBytes + size_t(slot_index) * kSpecSnapCompBytes;
}

inline constexpr size_t spec_comp_save_kv_off(uint32_t cidx) {
    return kSpecSnapCompSaveOff +
           size_t(cidx) * kSpecCompMaxRows * kKVDim * sizeof(float);
}

inline constexpr size_t spec_comp_save_gate_off(uint32_t cidx) {
    return kSpecSnapCompSaveOff +
           size_t(3 + cidx) * kSpecCompMaxRows * kKVDim * sizeof(float);
}

inline constexpr uint32_t page_latent_off(uint32_t i) { return i * kLatentBytes; }
inline constexpr uint32_t page_key_off(uint32_t i) { return kPageKeyOffset + i * kKeyBytes; }

// ---- synthetic words (identical constants/formulas to D197) ----------------
inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline std::array<uint8_t, 16> pat16(uint64_t tag, uint64_t a, uint64_t b,
                                     uint64_t c, uint64_t d) {
    uint64_t s = tag;
    for (uint64_t x : {a, b, c, d}) s = mix64(s ^ x);
    const uint64_t hi = mix64(s ^ 0xA5A5A5A5A5A5A5A5ULL);
    std::array<uint8_t, 16> out{};
    for (int i = 0; i < 8; ++i) {
        out[size_t(i)] = uint8_t(s >> (8 * i));
        out[size_t(8 + i)] = uint8_t(hi >> (8 * i));
    }
    return out;
}

inline std::array<uint8_t, kWindowBytes> row_bytes(uint32_t pos, uint32_t token,
                                                   uint32_t branch, uint32_t layer) {
    const auto p = pat16(0x1111D19700000001ULL, pos, token, branch, layer);
    std::array<uint8_t, kWindowBytes> out{};
    for (size_t i = 0; i < 33; ++i) std::memcpy(out.data() + i * 16, p.data(), 16);
    return out;
}

inline std::array<uint8_t, 2048> comp_kv_bytes(uint32_t pos, uint32_t token,
                                               uint32_t branch, uint32_t comp,
                                               uint32_t which) {
    const auto p = pat16(0x2222D19700000000ULL + which, pos, token, branch, comp);
    std::array<uint8_t, 2048> out{};
    for (size_t i = 0; i < 128; ++i) std::memcpy(out.data() + i * 16, p.data(), 16);
    return out;
}

struct Record {
    std::array<uint8_t, kLatentBytes> latent{};
    std::array<uint8_t, kKeyBytes> key{};
};

inline Record page_record_bytes(uint32_t source, uint32_t completed_pos,
                                uint32_t prev_token, uint32_t token, uint32_t branch) {
    const auto p = pat16(0x3333D19700000000ULL + source, completed_pos, token, branch,
                         prev_token);
    const auto q = pat16(0x4444D19700000000ULL + source, completed_pos, token, branch,
                         prev_token);
    Record out{};
    for (size_t i = 0; i < 18; ++i) std::memcpy(out.latent.data() + i * 16, p.data(), 16);
    for (size_t i = 0; i < kKeyBytes; ++i) out.key[i] = q[i % 16];
    return out;
}

inline int64_t eng_comp_id(uint32_t token) {
    return int64_t((uint64_t(token) * 2654435761ULL) & 0xFFFFULL);
}

inline void eng_hist_step(std::array<int64_t, 3>& hist, int64_t comp) {
    hist[2] = hist[1];
    hist[1] = hist[0];
    hist[0] = comp;
}

inline uint32_t spec_valid_rows(uint32_t rows, uint32_t emitted) {
    uint32_t v = emitted;
    if (v == 0) v = 1;
    if (v > rows) v = rows;
    return v;
}

inline uint32_t journal_restore_count(uint32_t rejected) {
    return rejected < kWindow ? rejected : kWindow;
}

// ---- counters --------------------------------------------------------------
struct Counters {
    uint64_t journal_save_w = 0;
    uint64_t journal_save_r = 0;
    uint64_t journal_restore_r = 0;
    uint64_t ring_eval_w = 0;
    uint64_t ring_promote_w = 0;
    uint64_t ring_restore_w = 0;
    uint64_t comp_snap_pre_w = 0;
    uint64_t comp_snap_post_w = 0;
    uint64_t comp_save_w = 0;
    uint64_t comp_eval_w = 0;
    uint64_t comp_promote_w = 0;
    uint64_t comp_replay_r = 0;
    uint64_t comp_replay_w = 0;
    uint64_t comp_pairs_w = 0;
    uint64_t page_snap_r = 0;
    uint64_t page_rec_journal_w = 0;
    uint64_t page_rec_journal_r = 0;
    uint64_t page_rec_eval_w = 0;
    uint64_t page_rec_promote_w = 0;
    uint64_t page_rec_restore_w = 0;
    uint64_t page_rec_restore_r = 0;
    uint64_t page_rec_cow_read_r = 0;
    uint64_t page_cow_copy_r = 0;
    uint64_t page_cow_copy_w = 0;
    uint64_t page_alloc = 0;
    uint64_t page_release = 0;
    uint64_t page_table_store_launches = 0;
    uint64_t ring_restore_launches = 0;
    uint64_t ring_scatter_launches = 0;
    uint64_t comp_replay_launches = 0;
    uint64_t d2d_copies = 0;
    uint64_t d2d_copy_bytes = 0;
    uint64_t page_cow_copies = 0;

    uint64_t write_bytes() const {
        return journal_save_w + ring_eval_w + ring_promote_w + ring_restore_w +
               comp_snap_pre_w + comp_snap_post_w + comp_save_w + comp_eval_w +
               comp_promote_w + comp_replay_w + comp_pairs_w +
               page_rec_journal_w + page_rec_eval_w + page_rec_promote_w +
               page_rec_restore_w + page_cow_copy_w;
    }
    uint64_t read_bytes() const {
        return journal_save_r + journal_restore_r + comp_replay_r + page_snap_r +
               page_rec_journal_r + page_rec_restore_r + page_rec_cow_read_r +
               page_cow_copy_r;
    }
    uint64_t moved_bytes() const { return write_bytes() + read_bytes(); }
    uint64_t launches() const {
        return ring_restore_launches + ring_scatter_launches + comp_replay_launches +
               page_table_store_launches;
    }
    uint64_t cow_copy_bytes() const { return page_cow_copies * kKvPageBytes; }
};

// ---- state, page pool, workspace ------------------------------------------
struct PagePool {
    static constexpr uint32_t kCapacity = 16;
    std::array<uint32_t, kCapacity> refcount{};
    std::vector<uint32_t> free_pages;
    std::array<std::vector<uint8_t>, kCapacity> payload;

    PagePool() {
        for (uint32_t i = kCapacity; i-- > 0;) free_pages.push_back(i);
    }

    PagePool clone() const {
        PagePool out;
        out.refcount = refcount;
        out.free_pages = free_pages;
        for (uint32_t i = 0; i < kCapacity; ++i)
            if (!payload[i].empty()) out.payload[i] = payload[i];
        return out;
    }

    uint32_t acquire() {
        if (free_pages.empty()) return kInvalidPage;
        const uint32_t pid = free_pages.back();
        free_pages.pop_back();
        if (pid >= kCapacity || refcount[pid] != 0) return kInvalidPage;
        refcount[pid] = 1;
        payload[pid].assign(kKvPageBytes, 0);
        return pid;
    }

    bool release(uint32_t pid) {
        if (pid >= kCapacity || refcount[pid] == 0) return false;
        if (--refcount[pid] == 0) {
            free_pages.push_back(pid);
            payload[pid].clear();
        }
        return true;
    }
};

struct State {
    uint32_t processed = 0;
    uint32_t emitted = 0;
    bool finished = false;
    std::vector<uint32_t> pos_tokens;
    std::vector<uint32_t> emitted_tokens;
    uint32_t anchor = 0;
    std::vector<uint8_t> ring;
    std::vector<uint8_t> comp_state;
    std::vector<uint32_t> pages;
    std::vector<uint32_t> page_table_dev;
    std::array<int64_t, 3> eng_hist{-1, -1, -1};
    PagePool pool;

    State()
        : ring(kSpecSnapWinBytes, 0),
          comp_state(kSpecSnapCompBytes, 0),
          pages(kPageTableStride, kInvalidPage),
          page_table_dev(kPageTableStride, kInvalidPage) {}

    State clone() const {
        State out;
        out.processed = processed;
        out.emitted = emitted;
        out.finished = finished;
        out.pos_tokens = pos_tokens;
        out.emitted_tokens = emitted_tokens;
        out.anchor = anchor;
        out.ring = ring;
        out.comp_state = comp_state;
        out.pages = pages;
        out.page_table_dev = page_table_dev;
        out.eng_hist = eng_hist;
        out.pool = pool.clone();
        return out;
    }
};

struct RecJournalEntry {
    uint32_t phys = 0;
    uint32_t index = 0;
    uint32_t slot = 0;
};

struct ForkWorkspace {
    std::vector<uint8_t> spec_snap;
    std::array<int32_t, kWindow> ring_journal;
    std::vector<RecJournalEntry> rec_journal;
    uint32_t ring_used = 0;
    uint32_t rec_used = 0;

    ForkWorkspace() : spec_snap(kSpecSnapBytes, 0) { begin_step(); }

    void begin_step() {
        ring_journal.fill(-1);
        rec_journal.clear();
        ring_used = 0;
        rec_used = 0;
    }
};

// ---- shape caps ------------------------------------------------------------
enum class ShapeStatus {
    Ok,
    Invalid,
    ExceedsHybridCap,
    ExceedsSingleSeqCap,
    ExceedsBatchCap,
    SpanOutOfRange,
};

inline const char* shape_status_name(ShapeStatus s) {
    switch (s) {
        case ShapeStatus::Ok: return "ok";
        case ShapeStatus::Invalid: return "invalid";
        case ShapeStatus::ExceedsHybridCap: return "unsupported_hybrid_cap";
        case ShapeStatus::ExceedsSingleSeqCap: return "unsupported_single_seq_cap";
        case ShapeStatus::ExceedsBatchCap: return "unsupported_batch_cap";
        case ShapeStatus::SpanOutOfRange: return "unsupported_span";
    }
    return "invalid";
}

inline ShapeStatus check_shape(uint32_t p0, uint32_t C, uint32_t S,
                               uint32_t* rows_out = nullptr) {
    if (S == 0) return ShapeStatus::Invalid;
    const uint64_t rows = uint64_t(1) + C + uint64_t(2) * S;
    if (rows_out) *rows_out = rows <= UINT32_MAX ? uint32_t(rows) : UINT32_MAX;
    if (rows > kSpecBatchRows) return ShapeStatus::ExceedsBatchCap;
    if (rows > kSpecMaxRows) return ShapeStatus::ExceedsSingleSeqCap;
    if (rows > kHybridMaxRows) return ShapeStatus::ExceedsHybridCap;
    const uint64_t max_pos = uint64_t(p0) + C + S;
    if (max_pos >= kContextMax) return ShapeStatus::SpanOutOfRange;
    if (max_pos / kPageTokens >= uint64_t(kPageTableStride)) return ShapeStatus::SpanOutOfRange;
    return ShapeStatus::Ok;
}

enum class Winner { A, B };

inline const char* winner_name(Winner w) { return w == Winner::A ? "A" : "B"; }

struct RowInfo {
    uint32_t row = 0;
    uint32_t depth = 0;
    uint32_t abs_pos = 0;
    uint32_t token = 0;
    uint32_t branch = 0;
    uint32_t prev_token = 0;
};

struct ForkPlan {
    uint32_t p0 = 0;
    uint32_t C = 0;
    uint32_t S = 0;
    uint32_t T = 0;
    uint32_t tag = 0;
    std::vector<uint32_t> trunk_tokens;
    std::array<std::vector<uint32_t>, 2> suffix; // 0=A, 1=B
    std::vector<RowInfo> rows;
    uint32_t row_count = 0;
};

inline bool make_fork_plan(const State& parent, uint32_t p0, uint32_t C,
                           uint32_t S, uint32_t tag, ForkPlan& plan) {
    if (check_shape(p0, C, S) != ShapeStatus::Ok) return false;
    if (parent.processed != p0 || parent.pos_tokens.size() != p0) return false;
    plan = ForkPlan{};
    plan.p0 = p0;
    plan.C = C;
    plan.S = S;
    plan.T = C + 1;
    plan.tag = tag;
    plan.trunk_tokens.resize(plan.T);
    plan.trunk_tokens[0] = parent.anchor;
    for (uint32_t d = 1; d < plan.T; ++d)
        plan.trunk_tokens[d] = 4000u + tag * 200u + d;
    for (uint32_t j = 0; j < S; ++j) {
        plan.suffix[0].push_back(6000u + tag * 200u + j);
        plan.suffix[1].push_back(7000u + tag * 200u + j);
    }
    plan.rows.reserve(plan.T + 2 * S);
    for (uint32_t d = 0; d < plan.T; ++d) {
        const uint32_t prev = d == 0 ? (p0 > 0 ? parent.pos_tokens[p0 - 1] : 0u)
                                     : plan.trunk_tokens[d - 1];
        plan.rows.push_back({uint32_t(plan.rows.size()), d, p0 + d,
                             plan.trunk_tokens[d], 0u, prev});
    }
    for (uint32_t j = 0; j < S; ++j) {
        const uint32_t depth = plan.T + j;
        const uint32_t pos = p0 + depth;
        for (uint32_t name = 0; name < 2; ++name) {
            const uint32_t prev = j == 0 ? plan.trunk_tokens.back()
                                         : plan.suffix[name][j - 1];
            plan.rows.push_back({uint32_t(plan.rows.size()), depth, pos,
                                 plan.suffix[name][j], 1u + name, prev});
        }
    }
    plan.row_count = uint32_t(plan.rows.size());
    return plan.row_count == 1u + C + 2u * S && plan.row_count <= kHybridMaxRows;
}

inline uint32_t committed_token(const ForkPlan& plan, uint32_t r, Winner winner) {
    if (r < plan.T) return plan.trunk_tokens[r];
    return plan.suffix[winner == Winner::B ? 1u : 0u][r - plan.T];
}

inline uint32_t committed_branch(const ForkPlan& plan, uint32_t r, Winner winner) {
    return r < plan.T ? 0u : (winner == Winner::A ? 1u : 2u);
}

struct CommittedPath {
    uint32_t kept = 0;
    std::vector<uint32_t> toks;
    std::vector<uint32_t> branches;
    std::vector<uint32_t> emits;
};

inline bool build_committed_path(const ForkPlan& plan, uint32_t kept, Winner winner,
                                 uint32_t terminal_emit, uint32_t eos_id,
                                 CommittedPath& out) {
    if (kept > plan.T + plan.S) return false;
    out = CommittedPath{};
    out.kept = kept;
    out.toks.reserve(kept);
    out.branches.reserve(kept);
    for (uint32_t r = 0; r < kept; ++r) {
        out.toks.push_back(committed_token(plan, r, winner));
        out.branches.push_back(committed_branch(plan, r, winner));
    }
    if (kept > 0) {
        for (uint32_t r = 1; r < kept; ++r) out.emits.push_back(out.toks[r]);
        out.emits.push_back(terminal_emit);
        if (eos_id != 0 && kept > 1) {
            for (uint32_t r = 0; r + 1 < out.emits.size(); ++r)
                if (out.emits[r] == eos_id) return false;
        }
    }
    return true;
}

// ---- shared state primitives ----------------------------------------------
inline bool ensure_page(State& st, uint32_t logical, Counters& ctr) {
    if (logical >= uint32_t(kPageTableStride)) return false;
    if (st.pages[logical] != kInvalidPage) return true;
    const uint32_t phys = st.pool.acquire();
    if (phys == kInvalidPage) return false;
    st.pages[logical] = phys;
    st.page_table_dev[logical] = phys;
    ++ctr.page_alloc;
    ++ctr.page_table_store_launches;
    return true;
}

inline bool write_record(State& st, uint32_t logical, uint32_t index, const Record& rec) {
    if (logical >= uint32_t(kPageTableStride) || index >= kPageRows) return false;
    const uint32_t phys = st.pages[logical];
    if (phys >= PagePool::kCapacity || st.pool.payload[phys].size() != kKvPageBytes)
        return false;
    auto& pay = st.pool.payload[phys];
    std::memcpy(pay.data() + page_latent_off(index), rec.latent.data(), kLatentBytes);
    std::memcpy(pay.data() + page_key_off(index), rec.key.data(), kKeyBytes);
    return true;
}

inline void store_comp_slice(std::vector<uint8_t>& comp, uint32_t c, uint32_t parity,
                             const std::array<uint8_t, 2048>& kv,
                             const std::array<uint8_t, 2048>& gate) {
    const size_t base = size_t(c) * 8192 + size_t(parity) * 2048;
    std::memcpy(comp.data() + base, kv.data(), 2048);
    std::memcpy(comp.data() + base + 4096, gate.data(), 2048);
}

inline void write_position_state(State& st, uint32_t pos, uint32_t token,
                                 uint32_t branch, uint32_t prev_token, bool has_prev) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        const auto rb = row_bytes(pos, token, branch, layer);
        std::memcpy(st.ring.data() + ring_local_off(layer, pos), rb.data(), kWindowBytes);
    }
    const uint32_t logical = pos / kPageTokens;
    if (logical >= uint32_t(kPageTableStride)) throw std::runtime_error("page table overflow");
    if (st.pages[logical] == kInvalidPage) {
        const uint32_t phys = st.pool.acquire();
        if (phys == kInvalidPage) throw std::runtime_error("page pool exhausted");
        st.pages[logical] = phys;
        st.page_table_dev[logical] = phys;
    }
    const uint32_t full_i = 192u + pos % kPageTokens;
    if (!write_record(st, logical, full_i, page_record_bytes(3, pos, 0, token, branch)))
        throw std::runtime_error("record write failed");
    if (pos & 1u) {
        if (!has_prev) throw std::runtime_error("odd position needs previous token");
        for (uint32_t s = 0; s < 3; ++s) {
            const uint32_t i = 64u * s + ((pos / 2u) % 64u);
            if (!write_record(st, logical, i,
                              page_record_bytes(s, pos, prev_token, token, branch)))
                throw std::runtime_error("record write failed");
        }
    }
    const uint32_t parity = pos & 1u;
    for (uint32_t c = 0; c < 3; ++c) {
        const auto kv = comp_kv_bytes(pos, token, branch, c, 0);
        const auto gate = comp_kv_bytes(pos, token, branch, c, 1);
        store_comp_slice(st.comp_state, c, parity, kv, gate);
    }
}

struct CompSlice {
    uint32_t c = 0;
    uint32_t parity = 0;
    std::array<uint8_t, 2048> kv{};
    std::array<uint8_t, 2048> gate{};
};

inline std::vector<CompSlice> state_slices_from_rows(
    uint32_t pos0, const std::vector<uint32_t>& tokens,
    const std::vector<uint32_t>& branches) {
    std::vector<CompSlice> out;
    const size_t n = tokens.size();
    if (n == 0) return out;
    const size_t first = n > 1 ? n - 2 : 0;
    std::array<int64_t, 2> last_row{-1, -1};
    for (size_t r = first; r < n; ++r) last_row[(pos0 + uint32_t(r)) & 1u] = int64_t(r);
    for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t parity = 0; parity < 2; ++parity) {
            const int64_t rr = last_row[parity];
            if (rr < 0) continue;
            const size_t r = size_t(rr);
            const uint32_t pos = pos0 + uint32_t(r);
            CompSlice s;
            s.c = c;
            s.parity = parity;
            s.kv = comp_kv_bytes(pos, tokens[r], branches[r], c, 0);
            s.gate = comp_kv_bytes(pos, tokens[r], branches[r], c, 1);
            out.push_back(s);
        }
    }
    return out;
}

inline bool save_ring_slot(ForkWorkspace& ws, State& st, uint32_t slot,
                           uint32_t jrow, Counters& ctr) {
    if (slot >= kWindow || jrow >= kSpecBatchRows) return false;
    if (ws.ring_journal[slot] >= 0) return true;
    ws.ring_journal[slot] = int32_t(jrow);
    ++ws.ring_used;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        const size_t lo = ring_local_off(layer, slot);
        const size_t jo = journal_off(layer, jrow);
        if (jo + kWindowBytes > kJournalBytes ||
            lo + kWindowBytes > st.ring.size()) return false;
        std::memcpy(ws.spec_snap.data() + jo, st.ring.data() + lo, kWindowBytes);
        ctr.journal_save_r += kWindowBytes;
        ctr.journal_save_w += kWindowBytes;
    }
    return true;
}

inline void write_ring_eval_row(State& st, uint32_t pos, uint32_t token,
                                uint32_t branch, uint32_t slot, Counters& ctr) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        const auto rb = row_bytes(pos, token, branch, layer);
        std::memcpy(st.ring.data() + ring_local_off(layer, slot), rb.data(), kWindowBytes);
        ctr.ring_eval_w += kWindowBytes;
    }
}

inline void write_ring_promote_row(State& st, uint32_t pos, uint32_t token,
                                   uint32_t branch, uint32_t slot, Counters& ctr) {
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        const auto rb = row_bytes(pos, token, branch, layer);
        std::memcpy(st.ring.data() + ring_local_off(layer, slot), rb.data(), kWindowBytes);
        ctr.ring_promote_w += kWindowBytes;
    }
}

inline bool save_record_journal(ForkWorkspace& ws, State& st, uint32_t phys,
                                uint32_t index, Counters& ctr) {
    for (const auto& e : ws.rec_journal)
        if (e.phys == phys && e.index == index) return true;
    const uint32_t slot = ws.rec_used;
    const size_t base = kForkRecordJournalOff + size_t(slot) * kKvRecordBytes;
    if (base + kKvRecordBytes > kForkRecordJournalOff + kForkRecordJournalMax)
        return false;
    if (phys >= PagePool::kCapacity || index >= kPageRows ||
        st.pool.payload[phys].size() != kKvPageBytes) return false;
    const auto& pay = st.pool.payload[phys];
    std::memcpy(ws.spec_snap.data() + base, pay.data() + page_latent_off(index), kLatentBytes);
    std::memcpy(ws.spec_snap.data() + base + kLatentBytes,
                pay.data() + page_key_off(index), kKeyBytes);
    ws.rec_journal.push_back({phys, index, slot});
    ++ws.rec_used;
    ctr.page_rec_journal_r += kKvRecordBytes;
    ctr.page_rec_journal_w += kKvRecordBytes;
    return true;
}

inline bool evaluate_suffix_ring(State& st, const ForkPlan& plan, ForkWorkspace& ws,
                                 Counters& ctr) {
    for (uint32_t j = 0; j < plan.S; ++j) {
        const uint32_t pos = plan.p0 + plan.T + j;
        const uint32_t slot = pos % kWindow;
        for (uint32_t name = 0; name < 2; ++name) {
            const uint32_t branch = 1u + name;
            if (ws.ring_journal[slot] < 0) {
                if (!save_ring_slot(ws, st, slot, j, ctr)) return false;
            }
            write_ring_eval_row(st, pos, plan.suffix[name][j], branch, slot, ctr);
        }
    }
    return true;
}

inline bool evaluate_private_comp(const ForkPlan& plan, ForkWorkspace& ws,
                                  Counters& ctr) {
    for (uint32_t name = 0; name < 2; ++name) {
        std::vector<uint32_t> toks = plan.trunk_tokens;
        std::vector<uint32_t> br(plan.T, 0u);
        toks.insert(toks.end(), plan.suffix[name].begin(), plan.suffix[name].end());
        br.insert(br.end(), plan.S, 1u + name);
        const auto slices = state_slices_from_rows(plan.p0, toks, br);
        const size_t base = kForkChildStateOff + size_t(name) * kForkChildStateBytes;
        if (base + kForkChildStateBytes > kSpecSnapBytes) return false;
        for (const auto& s : slices) {
            const size_t off = base + size_t(s.c) * 8192 + size_t(s.parity) * 2048;
            if (off + 4096 + 2048 > base + kForkChildStateBytes) return false;
            std::memcpy(ws.spec_snap.data() + off, s.kv.data(), 2048);
            std::memcpy(ws.spec_snap.data() + off + 4096, s.gate.data(), 2048);
            ctr.comp_eval_w += 4096;
        }
    }
    return true;
}

inline bool promote_ring(State& st, const ForkPlan& plan, const ForkWorkspace& ws,
                         const CommittedPath& path, Counters& ctr,
                         bool control_offset_no_common) {
    std::array<int32_t, kWindow> owner;
    owner.fill(-1);
    for (uint32_t r = 0; r < path.kept; ++r)
        owner[(plan.p0 + r) % kWindow] = int32_t(r);
    std::array<bool, kWindow> affected{};
    bool any = false;
    for (uint32_t slot = 0; slot < kWindow; ++slot)
        if (ws.ring_journal[slot] >= 0) {
            affected[slot] = true;
            any = true;
        }
    const uint32_t t_kept = std::min(path.kept, plan.T);
    for (uint32_t r = 0; r < t_kept; ++r) {
        affected[(plan.p0 + r) % kWindow] = true;
        any = true;
    }
    for (uint32_t slot = 0; slot < kWindow; ++slot) {
        if (!affected[slot]) continue;
        if (owner[slot] >= 0) {
            const uint32_t r = uint32_t(owner[slot]);
            write_ring_promote_row(st, plan.p0 + r, path.toks[r], path.branches[r],
                                   slot, ctr);
        } else if (ws.ring_journal[slot] >= 0) {
            const uint32_t jrow = uint32_t(ws.ring_journal[slot]);
            const uint32_t dest = control_offset_no_common
                                      ? (plan.p0 + jrow) % kWindow
                                      : slot;
            for (uint32_t layer = 0; layer < kLayers; ++layer) {
                const size_t jo = journal_off(layer, jrow);
                const size_t lo = ring_local_off(layer, dest);
                if (jo + kWindowBytes > kJournalBytes ||
                    lo + kWindowBytes > st.ring.size()) return false;
                std::memcpy(st.ring.data() + lo, ws.spec_snap.data() + jo, kWindowBytes);
                ctr.journal_restore_r += kWindowBytes;
                ctr.ring_restore_w += kWindowBytes;
            }
        }
    }
    if (any) ctr.ring_scatter_launches = 1;
    return true;
}

inline void promote_comp(const CommittedPath& path, uint32_t p0, State& st,
                         Counters& ctr) {
    const auto slices = state_slices_from_rows(p0, path.toks, path.branches);
    for (const auto& s : slices) {
        store_comp_slice(st.comp_state, s.c, s.parity, s.kv, s.gate);
        ctr.comp_promote_w += 4096;
    }
}

struct RecordLoc {
    uint32_t logical = 0;
    uint32_t index = 0;
};

inline std::vector<RecordLoc> prefix_record_keys(const State& parent) {
    std::vector<RecordLoc> out;
    for (uint32_t pos = 0; pos < parent.processed; ++pos) {
        const uint32_t logical = pos / kPageTokens;
        out.push_back({logical, 192u + pos % kPageTokens});
        if (pos & 1u) {
            for (uint32_t s = 0; s < 3; ++s)
                out.push_back({logical, 64u * s + ((pos / 2u) % 64u)});
        }
    }
    return out;
}

inline bool prefix_records_unchanged(const State& parent, const State& st,
                                     const std::vector<RecordLoc>& keys,
                                     std::string* why = nullptr) {
    for (const auto& loc : keys) {
        if (loc.logical >= uint32_t(kPageTableStride) ||
            st.pages[loc.logical] == kInvalidPage ||
            parent.pages[loc.logical] == kInvalidPage) {
            if (why) *why = "prefix page disappeared";
            return false;
        }
        const uint32_t sp = st.pages[loc.logical];
        const uint32_t pp = parent.pages[loc.logical];
        if (sp >= PagePool::kCapacity || pp >= PagePool::kCapacity ||
            st.pool.payload[sp].size() != kKvPageBytes ||
            parent.pool.payload[pp].size() != kKvPageBytes) {
            if (why) *why = "prefix payload missing";
            return false;
        }
        const auto& spay = st.pool.payload[sp];
        const auto& ppay = parent.pool.payload[pp];
        if (std::memcmp(spay.data() + page_latent_off(loc.index),
                        ppay.data() + page_latent_off(loc.index), kLatentBytes) != 0 ||
            std::memcmp(spay.data() + page_key_off(loc.index),
                        ppay.data() + page_key_off(loc.index), kKeyBytes) != 0) {
            if (why) *why = "prefix record changed";
            return false;
        }
    }
    return true;
}

struct PrefixCheck {
    bool ok = true;
    std::string why;
};

inline PrefixCheck check_prefix_invariants(const State& parent, const State& st,
                                           const ForkPlan& plan, uint32_t kept,
                                           const std::vector<RecordLoc>& keys) {
    const uint32_t first_logical = plan.p0 / kPageTokens;
    for (uint32_t l = 0; l < first_logical; ++l) {
        if (st.pages[l] != parent.pages[l]) return {false, "prefix pages changed"};
        if (st.page_table_dev[l] != parent.page_table_dev[l])
            return {false, "prefix page_table_dev changed"};
    }
    if (kept == 0) {
        if (st.comp_state != parent.comp_state) return {false, "comp_state changed"};
        if (st.ring != parent.ring) return {false, "ring changed"};
        if (st.pos_tokens != parent.pos_tokens ||
            st.emitted_tokens != parent.emitted_tokens)
            return {false, "token state changed"};
        if (st.processed != parent.processed || st.emitted != parent.emitted ||
            st.anchor != parent.anchor || st.finished != parent.finished)
            return {false, "counters changed"};
    }
    std::string why;
    if (!prefix_records_unchanged(parent, st, keys, &why)) return {false, why};
    if (kept <= 127) {
        const int64_t low = std::max<int64_t>(
            0, int64_t(plan.p0) + int64_t(kept) - int64_t(kWindow - 1));
        for (int64_t q = low; q < int64_t(plan.p0); ++q) {
            const uint32_t slot = uint32_t(q) % kWindow;
            for (uint32_t layer = 0; layer < kLayers; ++layer) {
                const size_t off = ring_local_off(layer, slot);
                if (std::memcmp(st.ring.data() + off, parent.ring.data() + off,
                                kWindowBytes) != 0)
                    return {false, "live prefix ring slot changed"};
            }
        }
    }
    return {true, ""};
}

enum class ForkStatus {
    Ok,
    InvalidPlan,
    ShapeRejected,
    PagePoolExhausted,
    JournalOverflow,
    ScratchOverflow,
};

struct ForkDiagnostics {
    ShapeStatus shape_status = ShapeStatus::Ok;
    bool eval_prefix_pages_ok = true;
    bool eval_prefix_table_ok = true;
    bool eval_prefix_comp_ok = true;
    bool eval_prefix_tokens_ok = true;
    bool eval_prefix_records_ok = true;
    bool prefix_ok = true;
    std::string prefix_why;
    uint32_t rows = 0;
    uint32_t kept = 0;
    uint32_t span_pages = 0;
    uint32_t journal_entries = 0;
    uint32_t record_journal_entries = 0;
    bool oob_page_span = false;
    uint32_t valid_rows = 0;
    uint32_t rows_restored = 0;
    bool pos_mode_abs = false;
};

struct ForkOutcome {
    ForkStatus status = ForkStatus::Ok;
    State state;
    Counters counters;
    ForkDiagnostics diag;
};

struct RunOptions {
    bool reset_workspace = true;
    // Negative-control switch only: restore a rejected suffix slot at
    // (p0 + journal_row) % kWindow, ignoring the trunk offset C.
    bool control_offset_no_common = false;
};

inline ForkOutcome run_fork_transaction(const State& parent, const ForkPlan& plan,
                                        uint32_t kept, Winner winner,
                                        uint32_t terminal_emit, uint32_t eos_id,
                                        ForkWorkspace& ws,
                                        const RunOptions& opts = {}) {
    ForkOutcome out;
    out.diag.rows = plan.row_count;
    out.diag.kept = kept;
    out.diag.shape_status = check_shape(plan.p0, plan.C, plan.S);
    if (out.diag.shape_status != ShapeStatus::Ok) {
        out.status = ForkStatus::ShapeRejected;
        return out;
    }
    if (plan.row_count != 1u + plan.C + 2u * plan.S || plan.row_count > kHybridMaxRows ||
        plan.T != plan.C + 1u || parent.processed != plan.p0 ||
        plan.trunk_tokens.empty() || plan.trunk_tokens[0] != parent.anchor) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    CommittedPath path;
    if (!build_committed_path(plan, kept, winner, terminal_emit, eos_id, path)) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    out.state = parent.clone();
    State& st = out.state;
    Counters& ctr = out.counters;
    ForkDiagnostics& diag = out.diag;
    if (opts.reset_workspace) ws.begin_step();

    const uint32_t p0 = plan.p0;
    const uint32_t first_logical = p0 / kPageTokens;
    const uint64_t max_pos = uint64_t(p0) + plan.C + plan.S;
    if (max_pos >= kContextMax) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    const uint32_t last_logical = uint32_t(max_pos / kPageTokens);
    if (last_logical >= uint32_t(kPageTableStride)) {
        out.status = ForkStatus::InvalidPlan;
        return out;
    }
    const uint32_t span_pages = last_logical - first_logical + 1;
    diag.span_pages = span_pages;
    std::vector<uint32_t> page_original(span_pages, kInvalidPage);
    for (uint32_t i = 0; i < span_pages; ++i) {
        const uint32_t logical = first_logical + i;
        page_original[i] = st.pages[logical];
        ctr.page_snap_r += 4;
        if (!ensure_page(st, logical, ctr)) {
            out.status = ForkStatus::PagePoolExhausted;
            return out;
        }
    }
    const auto prefix_keys = prefix_record_keys(parent);

    if (!evaluate_suffix_ring(st, plan, ws, ctr)) {
        out.status = ForkStatus::JournalOverflow;
        return out;
    }

    // Sibling-private page-record writes, first-touch record journal per
    // (physical page, record index), storing pre-step bytes.
    for (uint32_t j = 0; j < plan.S; ++j) {
        const uint32_t pos = p0 + plan.T + j;
        const uint32_t logical = pos / kPageTokens;
        if (logical >= uint32_t(kPageTableStride) || st.pages[logical] == kInvalidPage) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        const uint32_t phys = st.pages[logical];
        for (uint32_t name = 0; name < 2; ++name) {
            const uint32_t branch = 1u + name;
            const uint32_t tok = plan.suffix[name][j];
            const uint32_t full_i = 192u + pos % kPageTokens;
            if (!save_record_journal(ws, st, phys, full_i, ctr)) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            if (!write_record(st, logical, full_i,
                              page_record_bytes(3, pos, 0, tok, branch))) {
                out.status = ForkStatus::InvalidPlan;
                return out;
            }
            ctr.page_rec_eval_w += kKvRecordBytes;
            if (pos & 1u) {
                const uint32_t prev = j == 0 ? plan.trunk_tokens.back()
                                              : plan.suffix[name][j - 1];
                for (uint32_t s = 0; s < 3; ++s) {
                    const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                    if (!save_record_journal(ws, st, phys, i, ctr)) {
                        out.status = ForkStatus::ScratchOverflow;
                        return out;
                    }
                    if (!write_record(st, logical, i,
                                      page_record_bytes(s, pos, prev, tok, branch))) {
                        out.status = ForkStatus::InvalidPlan;
                        return out;
                    }
                    ctr.page_rec_eval_w += kKvRecordBytes;
                }
            }
        }
    }

    if (!evaluate_private_comp(plan, ws, ctr)) {
        out.status = ForkStatus::ScratchOverflow;
        return out;
    }

    // Prefix invariants immediately after evaluation (before promotion).
    for (uint32_t l = 0; l < first_logical; ++l) {
        diag.eval_prefix_pages_ok &=
            st.pages[l] == parent.pages[l];
        diag.eval_prefix_table_ok &=
            st.page_table_dev[l] == parent.page_table_dev[l];
    }
    diag.eval_prefix_comp_ok = (st.comp_state == parent.comp_state);
    diag.eval_prefix_tokens_ok =
        (st.pos_tokens == parent.pos_tokens &&
         st.emitted_tokens == parent.emitted_tokens &&
         st.processed == parent.processed && st.emitted == parent.emitted);
    diag.eval_prefix_records_ok = prefix_records_unchanged(parent, st, prefix_keys);

    if (!promote_ring(st, plan, ws, path, ctr, opts.control_offset_no_common)) {
        out.status = ForkStatus::JournalOverflow;
        return out;
    }

    // Pages newly allocated this step with no committed position are released.
    const bool has_commit = kept > 0;
    const uint32_t last_committed_logical =
        has_commit ? (p0 + kept - 1) / kPageTokens : 0u;
    std::vector<uint32_t> released;
    for (uint32_t i = 0; i < span_pages; ++i) {
        const uint32_t logical = first_logical + i;
        if (page_original[i] == kInvalidPage &&
            (!has_commit || logical > last_committed_logical))
            released.push_back(logical);
    }
    auto is_released = [&](uint32_t logical) {
        return std::find(released.begin(), released.end(), logical) != released.end();
    };

    // Desired completed records for the committed path.
    std::map<uint64_t, Record> desired;
    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t logical = pos / kPageTokens;
        const uint32_t tok = path.toks[r];
        const uint32_t br = path.branches[r];
        desired[(uint64_t(logical) << 16) | (192u + pos % kPageTokens)] =
            page_record_bytes(3, pos, 0, tok, br);
        if (pos & 1u) {
            const uint32_t prev =
                r > 0 ? path.toks[r - 1] : (pos > 0 ? parent.pos_tokens[pos - 1] : 0u);
            for (uint32_t s = 0; s < 3; ++s) {
                const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                desired[(uint64_t(logical) << 16) | i] =
                    page_record_bytes(s, pos, prev, tok, br);
            }
        }
    }

    std::array<int32_t, PagePool::kCapacity> phys_to_logical;
    phys_to_logical.fill(-1);
    for (uint32_t i = 0; i < span_pages; ++i) {
        const uint32_t logical = first_logical + i;
        const uint32_t phys = st.pages[logical];
        if (phys != kInvalidPage) {
            if (phys >= PagePool::kCapacity) {
                out.status = ForkStatus::InvalidPlan;
                return out;
            }
            phys_to_logical[phys] = int32_t(logical);
        }
    }

    // Restore uncommitted sibling-private records on live pages.
    for (const auto& e : ws.rec_journal) {
        if (e.phys >= PagePool::kCapacity) continue;
        const int32_t logical = phys_to_logical[e.phys];
        if (logical < 0) continue;
        if (is_released(uint32_t(logical))) continue;
        const uint64_t key = (uint64_t(uint32_t(logical)) << 16) | e.index;
        if (desired.find(key) != desired.end()) continue;
        const size_t base = kForkRecordJournalOff + size_t(e.slot) * kKvRecordBytes;
        if (base + kKvRecordBytes > kForkRecordJournalOff + kForkRecordJournalMax) {
            out.status = ForkStatus::ScratchOverflow;
            return out;
        }
        const uint32_t phys = st.pages[logical];
        if (phys >= PagePool::kCapacity || e.index >= kPageRows ||
            st.pool.payload[phys].size() != kKvPageBytes) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        auto& pay = st.pool.payload[phys];
        std::memcpy(pay.data() + page_latent_off(e.index),
                    ws.spec_snap.data() + base, kLatentBytes);
        std::memcpy(pay.data() + page_key_off(e.index),
                    ws.spec_snap.data() + base + kLatentBytes, kKeyBytes);
        ctr.page_rec_restore_r += kKvRecordBytes;
        ctr.page_rec_restore_w += kKvRecordBytes;
    }

    // Promote committed path records (trunk + winner suffix).
    for (const auto& [key, rec] : desired) {
        const uint32_t logical = uint32_t(key >> 16);
        const uint32_t index = uint32_t(key & 0xFFFFu);
        if (is_released(logical)) continue;
        if (!write_record(st, logical, index, rec)) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        ctr.page_rec_promote_w += kKvRecordBytes;
    }

    for (uint32_t logical : released) {
        const uint32_t phys = st.pages[logical];
        if (!st.pool.release(phys)) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        st.pages[logical] = kInvalidPage;
        st.page_table_dev[logical] = kInvalidPage;
        ++ctr.page_release;
        ++ctr.page_table_store_launches;
    }

    if (kept > 0) {
        promote_comp(path, p0, st, ctr);
        for (uint32_t tok : path.toks) eng_hist_step(st.eng_hist, eng_comp_id(tok));
        st.pos_tokens.insert(st.pos_tokens.end(), path.toks.begin(), path.toks.end());
        st.emitted_tokens.insert(st.emitted_tokens.end(), path.emits.begin(), path.emits.end());
        st.processed = p0 + kept;
        st.emitted = parent.emitted + kept;
        st.anchor = path.emits.back();
        if (eos_id != 0 && path.emits.back() == eos_id) st.finished = true;
    }

    const auto pc = check_prefix_invariants(parent, st, plan, kept, prefix_keys);
    diag.prefix_ok = pc.ok;
    diag.prefix_why = pc.why;
    diag.journal_entries = ws.ring_used;
    diag.record_journal_entries = ws.rec_used;
    return out;
}

} // namespace hm::fork
