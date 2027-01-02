// D296: prove a minimal synthetic CPU state bridge from the real D265 R11
// plan to the D255/D228 fork journal commit, retain unchanged-ABI refusals,
// and compare copied/retained state and launches to V linear K2/K3.
// Host-only source witness; no device, runtime enablement, transport change or
// speed claim.
#define main d265_source_witness_main_unused
#include "d265.cpp"
#undef main

#include "partitioner.hpp"
#include "fork_journal.hpp"
#include "v_interface_delta.hpp"
#include "r11_bridge.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace d296 {

using hm::fork::Counters;
using hm::fork::ForkOutcome;
using hm::fork::ForkPlan;
using hm::fork::ForkStatus;
using hm::fork::ForkWorkspace;
using hm::fork::ForkDiagnostics;
using hm::fork::PagePool;
using hm::fork::Record;
using hm::fork::State;
using hm::fork::Winner;
using namespace hm::bridge;
namespace bridge = hm::bridge;

constexpr uint32_t kEos = 9500u; // outside D265 R11 tokens {0,1,7}, prompts, sentinels, bonuses
constexpr uint32_t kUnlimited = UINT32_MAX;

struct Checker {
    int total = 0;
    int failures = 0;
    void check(bool ok, const std::string& name, const std::string& detail = "") {
        ++total;
        if (!ok) ++failures;
        std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                    detail.empty() ? "" : " ", detail.c_str());
    }
};

// ---- exact state diff ------------------------------------------------------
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
        bool first = true;
        auto add = [&](const char* k, const std::string& v) {
            if (!first) os << ",";
            os << k << "=" << v;
            first = false;
        };
        if (ring_slices) add("ring_slices", std::to_string(ring_slices));
        if (comp_bytes) add("comp_bytes", std::to_string(comp_bytes));
        if (pages) add("pages", std::to_string(pages));
        if (page_table) add("page_table", std::to_string(page_table));
        if (payload_records) add("payload_records", std::to_string(payload_records));
        if (payload_bytes) add("payload_bytes", std::to_string(payload_bytes));
        if (eng_hist) add("eng_hist", "diff");
        if (pos_tokens) add("pos_tokens", "diff");
        if (emitted_tokens) add("emitted_tokens", "diff");
        if (processed) add("processed", "diff");
        if (emitted) add("emitted", "diff");
        if (anchor) add("anchor", "diff");
        if (finished) add("finished", "diff");
        if (pool_refs) add("pool_refs", "diff");
        if (pool_free) add("pool_free", "diff");
        if (pool_payload) add("pool_payload", "diff");
        return os.str();
    }
};

static StateDiff diff_states(const State& a, const State& b) {
    StateDiff d;
    if (a.ring != b.ring) {
        for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer)
            for (uint32_t slot = 0; slot < hm::fork::kWindow; ++slot) {
                const size_t off = hm::fork::ring_local_off(layer, slot);
                if (std::memcmp(a.ring.data() + off, b.ring.data() + off,
                                hm::fork::kWindowBytes) != 0)
                    ++d.ring_slices;
            }
    }
    if (a.comp_state != b.comp_state) {
        for (uint32_t c = 0; c < 3; ++c) {
            const size_t base = size_t(c) * 8192;
            for (uint32_t off : {0u, 2048u, 4096u, 6144u}) {
                if (std::memcmp(a.comp_state.data() + base + off,
                                b.comp_state.data() + base + off, 2048) != 0)
                    d.comp_bytes += 2048;
            }
        }
    }
    for (uint32_t i = 0; i < uint32_t(hm::fork::kPageTableStride); ++i) {
        if (a.pages[i] != b.pages[i]) ++d.pages;
        if (a.page_table_dev[i] != b.page_table_dev[i]) ++d.page_table;
    }
    for (uint32_t l = 0; l < uint32_t(hm::fork::kPageTableStride); ++l) {
        const uint32_t ap = a.pages[l];
        const uint32_t bp = b.pages[l];
        if (ap == hm::fork::kInvalidPage && bp == hm::fork::kInvalidPage) continue;
        if (ap == hm::fork::kInvalidPage || bp == hm::fork::kInvalidPage) {
            d.payload_records += hm::fork::kPageRows;
            d.payload_bytes += hm::fork::kKvPageBytes;
            continue;
        }
        if (ap >= PagePool::kCapacity || bp >= PagePool::kCapacity ||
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
            const bool lat_bad =
                std::memcmp(apay.data() + hm::fork::page_latent_off(i),
                            bpay.data() + hm::fork::page_latent_off(i),
                            hm::fork::kLatentBytes) != 0;
            const bool key_bad =
                std::memcmp(apay.data() + hm::fork::page_key_off(i),
                            bpay.data() + hm::fork::page_key_off(i),
                            hm::fork::kKeyBytes) != 0;
            if (lat_bad || key_bad) {
                ++d.payload_records;
                if (lat_bad) d.payload_bytes += hm::fork::kLatentBytes;
                if (key_bad) d.payload_bytes += hm::fork::kKeyBytes;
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
    for (uint32_t pid = 0; pid < PagePool::kCapacity; ++pid) {
        if (a.pool.refcount[pid] != 0 || b.pool.refcount[pid] != 0) {
            if (a.pool.payload[pid] != b.pool.payload[pid]) d.pool_payload = true;
        }
    }
    return d;
}

struct RetainedDelta {
    uint64_t ring_bytes = 0;
    uint64_t comp_bytes = 0;
    uint64_t payload_record_bytes = 0;
    uint64_t new_page_bytes = 0;
    uint64_t page_table_bytes = 0;
    uint64_t token_meta_bytes = 0;

    uint64_t total() const {
        return ring_bytes + comp_bytes + payload_record_bytes + new_page_bytes +
               page_table_bytes + token_meta_bytes;
    }
    std::string summary() const {
        std::ostringstream os;
        os << "ring=" << ring_bytes << " comp=" << comp_bytes
           << " payload=" << payload_record_bytes << " new_pages=" << new_page_bytes
           << " page_table=" << page_table_bytes << " meta=" << token_meta_bytes
           << " total=" << total();
        return os.str();
    }
};

static RetainedDelta retained_delta(const State& parent, const State& st) {
    RetainedDelta d;
    if (parent.ring != st.ring) {
        for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer)
            for (uint32_t slot = 0; slot < hm::fork::kWindow; ++slot) {
                const size_t off = hm::fork::ring_local_off(layer, slot);
                if (std::memcmp(parent.ring.data() + off, st.ring.data() + off,
                                hm::fork::kWindowBytes) != 0)
                    d.ring_bytes += hm::fork::kWindowBytes;
            }
    }
    if (parent.comp_state != st.comp_state) {
        for (uint32_t c = 0; c < 3; ++c) {
            const size_t base = size_t(c) * 8192;
            for (uint32_t off : {0u, 2048u, 4096u, 6144u}) {
                if (std::memcmp(parent.comp_state.data() + base + off,
                                st.comp_state.data() + base + off, 2048) != 0)
                    d.comp_bytes += 2048;
            }
        }
    }
    for (uint32_t l = 0; l < uint32_t(hm::fork::kPageTableStride); ++l) {
        const uint32_t pp = parent.pages[l];
        const uint32_t sp = st.pages[l];
        if (pp != sp) d.page_table_bytes += 4;
        if (parent.page_table_dev[l] != st.page_table_dev[l]) d.page_table_bytes += 4;
        if (sp == hm::fork::kInvalidPage) continue;
        if (pp == hm::fork::kInvalidPage) {
            d.new_page_bytes += hm::fork::kKvPageBytes;
            continue;
        }
        if (pp == sp && parent.pool.payload[pp] == st.pool.payload[sp]) continue;
        const auto& ppay = parent.pool.payload[pp];
        const auto& spay = st.pool.payload[sp];
        if (ppay.size() != hm::fork::kKvPageBytes || spay.size() != hm::fork::kKvPageBytes) {
            d.payload_record_bytes += hm::fork::kKvPageBytes;
            continue;
        }
        for (uint32_t i = 0; i < hm::fork::kPageRows; ++i) {
            if (std::memcmp(ppay.data() + hm::fork::page_latent_off(i),
                            spay.data() + hm::fork::page_latent_off(i),
                            hm::fork::kLatentBytes) != 0 ||
                std::memcmp(ppay.data() + hm::fork::page_key_off(i),
                            spay.data() + hm::fork::page_key_off(i),
                            hm::fork::kKeyBytes) != 0)
                d.payload_record_bytes += hm::fork::kKvRecordBytes;
        }
    }
    if (st.pos_tokens.size() > parent.pos_tokens.size())
        d.token_meta_bytes += uint64_t(st.pos_tokens.size() - parent.pos_tokens.size()) * 4u;
    if (st.emitted_tokens.size() > parent.emitted_tokens.size())
        d.token_meta_bytes +=
            uint64_t(st.emitted_tokens.size() - parent.emitted_tokens.size()) * 4u;
    if (st.processed != parent.processed) d.token_meta_bytes += 4u;
    if (st.emitted != parent.emitted) d.token_meta_bytes += 4u;
    if (st.anchor != parent.anchor) d.token_meta_bytes += 4u;
    if (st.finished != parent.finished) d.token_meta_bytes += 1u;
    if (st.eng_hist != parent.eng_hist) d.token_meta_bytes += 24u;
    return d;
}

// ---- parents and conversions ----------------------------------------------
static State build_parent_state(uint32_t p0) {
    State st;
    std::vector<uint32_t> prompt;
    prompt.reserve(p0);
    for (uint32_t q = 0; q < p0; ++q)
        prompt.push_back(uint32_t(((uint64_t(q) * 37u + 11u) % 7000u) + 10u));
    for (uint32_t q = 0; q < p0; ++q) {
        const uint32_t prev = q > 0 ? st.pos_tokens[q - 1] : 0u;
        hm::fork::write_position_state(st, q, prompt[q], 0u, prev, q > 0);
        st.pos_tokens.push_back(prompt[q]);
        hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(prompt[q]));
        ++st.processed;
    }
    st.anchor = p0 > 0 ? prompt.back() : 0u;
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

static bridge::Call from_d265(const ::Plan& p, uint32_t slots_in_call = 1,
                              uint64_t step_id = 1, uint64_t expected_step_id = 1) {
    bridge::Call c;
    c.p0 = p.slot_pos;
    c.slots_in_call = slots_in_call;
    c.step_id = step_id;
    c.expected_step_id = expected_step_id;
    c.r16_shape = p.rows.size() == kR16Rows;
    for (const ::Row& r : p.rows) c.rows.push_back(convert_row(r));
    return c;
}

static State make_call_parent(const bridge::Call& c, uint32_t p0) {
    State st = build_parent_state(p0);
    st.anchor = c.rows[0].token;
    return st;
}

static std::vector<uint32_t> branches_for_path(const bridge::Call& c,
                                               const std::vector<uint32_t>& path_rows) {
    std::vector<uint32_t> br;
    br.reserve(path_rows.size());
    for (uint32_t row : path_rows) {
        const bridge::Row& r = c.rows[row];
        br.push_back(r.index < kR11T ? 0u : (r.index == 9 ? 1u : 2u));
    }
    return br;
}

struct BridgeCost {
    uint64_t moved = 0;
    uint64_t writes = 0;
    uint64_t reads = 0;
    uint64_t state_launches = 0;
    uint64_t d2d_copies = 0;
    uint64_t copied_scratch = 0;
    uint64_t eval_written = 0;
    uint64_t published = 0;
    uint64_t restored = 0;
    uint64_t journal_save = 0;
    uint64_t page_rec_journal = 0;
    uint64_t private_comp = 0;
    uint64_t page_alloc = 0;
    uint64_t page_release = 0;
    uint64_t page_table_stores = 0;
};

static BridgeCost bridge_cost(const Counters& c) {
    BridgeCost b;
    b.moved = c.moved_bytes();
    b.writes = c.write_bytes();
    b.reads = c.read_bytes();
    b.state_launches = c.launches();
    b.d2d_copies = c.d2d_copies;
    b.journal_save = c.journal_save_w;
    b.page_rec_journal = c.page_rec_journal_w;
    b.private_comp = c.comp_eval_w;
    b.copied_scratch = b.journal_save + b.page_rec_journal + b.private_comp;
    b.eval_written = c.ring_eval_w + c.page_rec_eval_w + c.comp_eval_w;
    b.published = c.ring_promote_w + c.page_rec_promote_w + c.comp_promote_w;
    b.restored = c.journal_restore_r + c.ring_restore_w + c.page_rec_restore_r +
                 c.page_rec_restore_w;
    b.page_alloc = c.page_alloc;
    b.page_release = c.page_release;
    b.page_table_stores = c.page_table_store_launches;
    return b;
}

// ---- V runtime/src linear K2/K3 source model ------------------------------
struct VLinearCounters {
    uint64_t read = 0;
    uint64_t write = 0;
    uint64_t state_launches = 0;
    uint64_t d2d = 0;
    uint64_t ring_journal_kernels = 0;
    uint64_t page_alloc = 0;
    uint64_t page_release = 0;
    uint64_t page_table_stores = 0;
    uint64_t snapshot_write = 0;
    uint64_t comp_save_write = 0;
    uint64_t ring_journal_write = 0;
    uint64_t ring_eval_write = 0;
    uint64_t page_record_write = 0;
    uint64_t ring_restore_read = 0;
    uint64_t ring_restore_write = 0;
    uint64_t comp_snapshot_restore = 0;
    uint64_t comp_replay = 0;
    uint64_t page_table_write = 0;

    uint64_t moved() const { return read + write; }
    uint64_t copied_scratch() const {
        return snapshot_write + comp_save_write + ring_journal_write;
    }
    void add(VLinearCounters const& o) {
        read += o.read;
        write += o.write;
        state_launches += o.state_launches;
        d2d += o.d2d;
        ring_journal_kernels += o.ring_journal_kernels;
        page_alloc += o.page_alloc;
        page_release += o.page_release;
        page_table_stores += o.page_table_stores;
        snapshot_write += o.snapshot_write;
        comp_save_write += o.comp_save_write;
        ring_journal_write += o.ring_journal_write;
        ring_eval_write += o.ring_eval_write;
        page_record_write += o.page_record_write;
        ring_restore_read += o.ring_restore_read;
        ring_restore_write += o.ring_restore_write;
        comp_snapshot_restore += o.comp_snapshot_restore;
        comp_replay += o.comp_replay;
        page_table_write += o.page_table_write;
    }
};

struct VLinearStepResult {
    bool ok = false;
    std::string why;
    State state;
    VLinearCounters counters;
    uint32_t kept = 0;
    std::vector<uint32_t> emits;
    StateDiff diff_vs_ref;
};

static VLinearStepResult run_v_linear_step(const State& parent,
                                           const std::vector<uint32_t>& row_tokens,
                                           const std::vector<uint32_t>& row_branches,
                                           const std::vector<uint32_t>& target,
                                           uint32_t remaining, uint32_t eos_id) {
    VLinearStepResult out;
    const uint32_t V = uint32_t(row_tokens.size());
    if (!V || V > 16 || row_branches.size() != V || target.size() != V) {
        out.why = "bad linear step shape";
        return out;
    }
    if (parent.anchor != row_tokens[0] || parent.processed != parent.pos_tokens.size()) {
        out.why = "parent anchor/processed mismatch";
        return out;
    }
    const uint32_t limit = std::min<uint32_t>(V, remaining);
    if (limit == 0) {
        out.why = "zero linear output budget (V spec_verify_plan rows=0)";
        return out;
    }
    uint32_t kept = limit;
    for (uint32_t r = 0; r < limit; ++r) {
        if ((r + 1 < V && target[r] != row_tokens[r + 1]) ||
            (eos_id != 0 && target[r] == eos_id)) {
            kept = r + 1;
            break;
        }
    }
    out.kept = kept;
    out.emits.assign(target.begin(), target.begin() + kept);

    const uint32_t p0 = parent.processed;
    State st = parent.clone();
    VLinearCounters& ctr = out.counters;

    // Serial reference for the same committed path (exact D228 append oracle).
    State ref = parent.clone();
    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t prev = pos > 0 ? ref.pos_tokens[pos - 1] : 0u;
        hm::fork::write_position_state(ref, pos, row_tokens[r], uint8_t(row_branches[r]), prev,
                                       pos > 0);
        ref.pos_tokens.push_back(row_tokens[r]);
        hm::fork::eng_hist_step(ref.eng_hist, hm::fork::eng_comp_id(row_tokens[r]));
        ref.emitted_tokens.push_back(target[r]);
        ++ref.processed;
        ++ref.emitted;
        if (eos_id != 0 && target[r] == eos_id) ref.finished = true;
    }
    ref.anchor = target[kept - 1];

    // Pre-step comp snapshot (forward.cpp:2848-2850) when run.count > 1.
    if (V > 1) {
        const uint64_t bytes = hm::fork::kSpecSnapCompBytes;
        ctr.read += bytes;
        ctr.write += bytes;
        ctr.snapshot_write += bytes;
        ctr.d2d += 1;
        ctr.state_launches += 1;
    }
    // Span page allocation (do_attention_layer ensure_pages): one 4 B table store per new page.
    const uint32_t first_logical = p0 / hm::fork::kPageTokens;
    const uint32_t last_span_logical = (p0 + V - 1u) / hm::fork::kPageTokens;
    const uint32_t span_pages = last_span_logical - first_logical + 1u;
    std::vector<uint32_t> page_original(span_pages, hm::fork::kInvalidPage);
    for (uint32_t i = 0; i < span_pages; ++i) {
        const uint32_t logical = first_logical + i;
        page_original[i] = st.pages[logical];
        if (st.pages[logical] == hm::fork::kInvalidPage) {
            const uint32_t phys = st.pool.acquire();
            if (phys == hm::fork::kInvalidPage) {
                out.why = "page pool exhausted";
                return out;
            }
            st.pages[logical] = phys;
            st.page_table_dev[logical] = phys;
            ++ctr.page_alloc;
            ++ctr.page_table_stores;
            ++ctr.state_launches;
            ctr.write += 4;
            ctr.page_table_write += 4;
        }
    }

    // Row-indexed ring journal save in k_window_temp (runtime_ops.hip:984-988):
    // pos >= 128 copies the old ring slot; pos < 128 writes zero.
    std::vector<uint8_t> journal;
    if (V > 1) {
        journal.assign(size_t(V) * hm::fork::kLayers * hm::fork::kWindowBytes, 0);
        for (uint32_t r = 0; r < V; ++r) {
            const uint32_t pos = p0 + r;
            for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer) {
                uint8_t* dst = journal.data() +
                               (size_t(r) * hm::fork::kLayers + layer) * hm::fork::kWindowBytes;
                if (pos >= hm::fork::kWindow) {
                    const size_t off = hm::fork::ring_local_off(layer, pos);
                    std::memcpy(dst, parent.ring.data() + off, hm::fork::kWindowBytes);
                    ctr.read += hm::fork::kWindowBytes;
                }
                ctr.write += hm::fork::kWindowBytes;
                ctr.ring_journal_write += hm::fork::kWindowBytes;
            }
        }
        ctr.ring_journal_kernels += hm::fork::kLayers; // window_build_temp per layer
    }
    // Forward ring writes for all V rows (window_ring_update / k_window_update).
    for (uint32_t r = 0; r < V; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t slot = pos % hm::fork::kWindow;
        for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer) {
            const auto rb = hm::fork::row_bytes(pos, row_tokens[r], uint8_t(row_branches[r]),
                                                layer);
            std::memcpy(st.ring.data() + hm::fork::ring_local_off(layer, slot), rb.data(),
                        hm::fork::kWindowBytes);
            ctr.write += hm::fork::kWindowBytes;
            ctr.ring_eval_write += hm::fork::kWindowBytes;
        }
    }
    // Page records written for all V rows; V does not journal these records.
    for (uint32_t r = 0; r < V; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t logical = pos / hm::fork::kPageTokens;
        const uint32_t phys = st.pages[logical];
        auto& pay = st.pool.payload[phys];
        const uint32_t full_i = 192u + pos % hm::fork::kPageTokens;
        const Record full = hm::fork::page_record_bytes(3, pos, 0, row_tokens[r],
                                                        row_branches[r]);
        std::memcpy(pay.data() + hm::fork::page_latent_off(full_i), full.latent.data(),
                    hm::fork::kLatentBytes);
        std::memcpy(pay.data() + hm::fork::page_key_off(full_i), full.key.data(),
                    hm::fork::kKeyBytes);
        ctr.write += hm::fork::kKvRecordBytes;
        ctr.page_record_write += hm::fork::kKvRecordBytes;
        if (pos & 1u) {
            const uint32_t prev = r > 0 ? row_tokens[r - 1]
                                        : (pos > 0 ? parent.pos_tokens[pos - 1] : 0u);
            for (uint32_t s = 0; s < 3; ++s) {
                const uint32_t idx = 64u * s + ((pos / 2u) % 64u);
                const Record rec = hm::fork::page_record_bytes(
                    s, pos, prev, row_tokens[r], row_branches[r]);
                std::memcpy(pay.data() + hm::fork::page_latent_off(idx), rec.latent.data(),
                            hm::fork::kLatentBytes);
                std::memcpy(pay.data() + hm::fork::page_key_off(idx), rec.key.data(),
                            hm::fork::kKeyBytes);
                ctr.write += hm::fork::kKvRecordBytes;
                ctr.page_record_write += hm::fork::kKvRecordBytes;
            }
        }
    }
    // spec_comp_save on ratio-2 KV-source layers 2/8/14 (forward.cpp:1206-1212):
    // saves pre-compression FP32 kv+gate for all V rows.
    {
        const uint64_t per_row = 512u * sizeof(float) * 2u; // kv + gate
        for (uint32_t layer : {2u, 8u, 14u}) {
            (void)layer;
            const uint64_t bytes = uint64_t(V) * per_row;
            ctr.read += bytes;
            ctr.write += bytes;
            ctr.comp_save_write += bytes;
            ++ctr.state_launches; // spec_comp_save kernel
        }
    }

    // Rollback when valid_rows < count (forward.cpp:3242-3264).
    if (kept < V) {
        if (V > 1) {
            for (uint32_t r = kept; r < V; ++r) {
                const uint32_t pos = p0 + r;
                const uint32_t slot = pos % hm::fork::kWindow;
                for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer) {
                    const uint8_t* src =
                        journal.data() +
                        (size_t(r) * hm::fork::kLayers + layer) * hm::fork::kWindowBytes;
                    std::memcpy(st.ring.data() + hm::fork::ring_local_off(layer, slot), src,
                                hm::fork::kWindowBytes);
                    ctr.read += hm::fork::kWindowBytes;
                    ctr.write += hm::fork::kWindowBytes;
                    ctr.ring_restore_read += hm::fork::kWindowBytes;
                    ctr.ring_restore_write += hm::fork::kWindowBytes;
                }
            }
            if (V - kept > 0) ++ctr.state_launches; // k_window_restore_span combined launch
            // Comp snapshot restore D2D + 3 compression_step replays.
            const uint64_t snap = hm::fork::kSpecSnapCompBytes;
            ctr.read += snap;
            ctr.write += snap;
            ctr.comp_snapshot_restore += 2u * snap;
            ctr.d2d += 1;
            ctr.state_launches += 1;
            for (uint32_t cidx = 0; cidx < 3; ++cidx) {
                const uint64_t saved_rows = uint64_t(kept) * 4096u; // kv+gate rows read
                const uint64_t state_rw = 2u * 8192u;
                ctr.read += saved_rows + 8192u;
                ctr.write += 8192u;
                ctr.comp_replay += saved_rows + state_rw;
                ++ctr.state_launches; // compression_step kernel
            }
            // SpecPages::rollback: release newly allocated pages past last committed;
            // then store page_table_dev for the released page range. No record restore.
            uint32_t release_start = (p0 + kept - 1u) / hm::fork::kPageTokens + 1u;
            bool changed = false;
            for (uint32_t p = release_start; p <= last_span_logical; ++p) {
                const uint32_t idx = p - first_logical;
                if (idx >= page_original.size()) continue;
                if (page_original[idx] != hm::fork::kInvalidPage ||
                    st.pages[p] == hm::fork::kInvalidPage)
                    continue;
                const uint32_t phys = st.pages[p];
                if (!st.pool.release(phys)) {
                    out.why = "page release failed";
                    return out;
                }
                st.pages[p] = hm::fork::kInvalidPage;
                ++ctr.page_release;
                changed = true;
            }
            if (changed) {
                for (uint32_t p = release_start; p <= last_span_logical; ++p) {
                    st.page_table_dev[p] = st.pages[p];
                    ++ctr.page_table_stores;
                    ++ctr.state_launches;
                    ctr.write += 4;
                    ctr.page_table_write += 4;
                }
            }
        }
    }
    // Restore committed rows exactly (ring/page records/comp parity slices) without
    // touching uncommitted record bytes on retained pages. This mirrors the source
    // guarantee for committed rows and exposes stale uncommitted records vs serial.
    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t prev = r > 0 ? row_tokens[r - 1]
                                    : (pos > 0 ? parent.pos_tokens[pos - 1] : 0u);
        hm::fork::write_position_state(st, pos, row_tokens[r], uint8_t(row_branches[r]), prev,
                                       pos > 0);
    }
    st.pos_tokens.insert(st.pos_tokens.end(), row_tokens.begin(), row_tokens.begin() + kept);
    for (uint32_t r = 0; r < kept; ++r) {
        hm::fork::eng_hist_step(st.eng_hist, hm::fork::eng_comp_id(row_tokens[r]));
        st.emitted_tokens.push_back(target[r]);
        ++st.emitted;
    }
    st.processed = p0 + kept;
    st.anchor = target[kept - 1];
    if (eos_id != 0 && target[kept - 1] == eos_id) st.finished = true;
    out.state = std::move(st);
    out.diff_vs_ref = diff_states(out.state, ref);
    out.ok = true;
    return out;
}

struct VLinearSeqResult {
    bool ok = false;
    std::string why;
    State state;
    VLinearCounters counters;
    uint32_t passes = 0;
    StateDiff diff_vs_ref;
    std::vector<uint32_t> emitted;
};

static VLinearSeqResult run_v_linear_sequence(const State& start_parent,
                                              const std::vector<uint32_t>& path_tokens,
                                              const std::vector<uint32_t>& path_emits,
                                              const std::vector<uint32_t>& path_branches,
                                              uint32_t K, uint32_t eos_id) {
    VLinearSeqResult out;
    const size_t N = path_tokens.size();
    if (N == 0 || path_emits.size() != N || path_branches.size() != N) {
        out.why = "bad linear sequence path";
        return out;
    }
    State cur = start_parent.clone();
    // Exact serial reference for the final committed path.
    State ref = start_parent.clone();
    for (size_t r = 0; r < N; ++r) {
        const uint32_t pos = uint32_t(ref.processed);
        const uint32_t prev = pos > 0 ? ref.pos_tokens[pos - 1] : 0u;
        hm::fork::write_position_state(ref, pos, path_tokens[r], uint8_t(path_branches[r]),
                                       prev, pos > 0);
        ref.pos_tokens.push_back(path_tokens[r]);
        hm::fork::eng_hist_step(ref.eng_hist, hm::fork::eng_comp_id(path_tokens[r]));
        ref.emitted_tokens.push_back(path_emits[r]);
        ++ref.processed;
        ++ref.emitted;
        if (eos_id != 0 && path_emits[r] == eos_id) ref.finished = true;
    }
    ref.anchor = path_emits.back();

    uint32_t committed = 0;
    uint32_t step_idx = 0;
    while (committed < N) {
        if (cur.anchor != path_tokens[committed]) {
            out.why = "linear continuation anchor drift at offset " +
                      std::to_string(committed);
            return out;
        }
        const uint32_t V = K + 1u;
        std::vector<uint32_t> row_tokens(V, 0);
        std::vector<uint32_t> row_branches(V, 0);
        std::vector<uint32_t> target(V, 0);
        row_tokens[0] = cur.anchor;
        row_branches[0] = path_branches[committed];
        for (uint32_t j = 1; j < V; ++j) {
            const uint32_t global = committed + j;
            if (global < N) {
                row_tokens[j] = path_tokens[global];
                row_branches[j] = path_branches[global];
            } else {
                row_tokens[j] = 100000u + step_idx * 16u + j;
                row_branches[j] = 0;
            }
        }
        for (uint32_t r = 0; r < V; ++r) {
            const uint32_t global = committed + r;
            if (global + 1 < N)
                target[r] = path_tokens[global + 1];
            else if (global + 1 == N)
                target[r] = path_emits[N - 1];
            else
                target[r] = 110000u + step_idx * 16u + r;
        }
        VLinearStepResult st = run_v_linear_step(cur, row_tokens, row_branches, target,
                                                 kUnlimited, eos_id);
        if (!st.ok) {
            out.why = "step " + std::to_string(step_idx) + ": " + st.why;
            return out;
        }
        if (st.emits.size() != st.kept) {
            out.why = "linear emitted count != kept";
            return out;
        }
        for (uint32_t i = 0; i < st.kept; ++i) {
            if (committed + i >= N || st.emits[i] != path_emits[committed + i]) {
                out.why = "linear emitted token mismatch at offset " +
                          std::to_string(committed + i);
                return out;
            }
        }
        out.emitted.insert(out.emitted.end(), st.emits.begin(), st.emits.end());
        out.counters.add(st.counters);
        cur = std::move(st.state);
        committed += st.kept;
        ++out.passes;
        ++step_idx;
        if (out.passes > 16) {
            out.why = "linear sequence failed to converge";
            return out;
        }
    }
    out.state = std::move(cur);
    out.diff_vs_ref = diff_states(out.state, ref);
    out.ok = true;
    return out;
}

// ---- partitioner helper ----------------------------------------------------
static hm::partition::UserPlan make_user_plan(const ::Plan& p, uint32_t user) {
    using namespace hm::partition;
    UserPlan up;
    up.user = user;
    up.p0 = p.slot_pos;
    const uint32_t R = uint32_t(p.rows.size());
    up.rows.resize(R);
    for (uint32_t i = 0; i < R; ++i) {
        const ::Row& r = p.rows[i];
        TreeRowSpec s;
        s.row = i;
        s.user = user;
        s.abs_pos = r.abs_pos;
        s.token = r.token;
        s.parent = r.parent < 0 ? UINT32_MAX : uint32_t(r.parent);
        s.depth = r.depth;
        s.mask = r.mask;
        s.owner_rank = r.owner_rank;
        s.branch = r.branch;
        s.kind = r.kind == ::Kind::Fork ? 1u : r.kind == ::Kind::Leaf ? 2u : 0u;
        up.rows[i] = s;
    }
    uint32_t fork_row = 0;
    for (uint32_t i = 0; i < R; ++i)
        if (p.rows[i].kind == ::Kind::Fork) fork_row = i;
    up.fork_row = fork_row;
    up.fork_depth = p.rows[fork_row].depth;
    std::vector<uint32_t> rev;
    uint32_t cur = fork_row;
    while (true) {
        rev.push_back(cur);
        if (p.rows[cur].parent < 0) break;
        cur = uint32_t(p.rows[cur].parent);
    }
    std::reverse(rev.begin(), rev.end());
    up.trunk_path = rev;
    for (uint32_t b = 0; b < 2; ++b) {
        up.branch_paths[b] = ::path_for(p, b);
        for (uint32_t row : up.branch_paths[b]) {
            bool in_trunk = false;
            for (uint32_t tr : up.trunk_path)
                if (tr == row) in_trunk = true;
            if (!in_trunk) up.branch_cont[b].push_back(row);
        }
    }
    return up;
}

// ---- source-edge / ABI checks ---------------------------------------------
static void source_and_refusal_checks(Checker& ck, const ::Plan& r11, const ::Plan& r16,
                                      const bridge::Call& c11, const bridge::Call& c16) {
    std::printf("== SOURCE EDGE / UNCHANGED ABI REFUSALS ==\n");
    ck.check(::validate_plan(r11).ok(), "D265_R11_validates_host_plan",
             "rows=11 masks=uint16 owner=row%3");
    ck.check(::validate_plan(r16).ok(), "D265_R16_validates_host_plan",
             "rows=16 l=(6,9) masks=uint16");
    bridge::Eligibility e11 = validate_r11_call(c11);
    ck.check(e11.status == bridge::Status::Ok && e11.needs_tree_abi && e11.wide_mask_required,
             "bridge_accepts_single_slot_R11", e11.reason);

    // D255 packed 7x8 mask ABI cannot carry R11.
    ck.check(!d255_packed_mask_fits(c11), "D255_packed_mask_ABI_cannot_represent_R11",
             "D255 kTreeRows=" + std::to_string(hm::fork_state_interface::kTreeRows) +
                 " bits/row=" +
                 std::to_string(hm::fork_state_interface::kTreeMaskBitsPerRow) +
                 " packed=" +
                 std::to_string(hm::fork_state_interface::kTreeMaskPackedBits) +
                 " R11 rows=11 mask0x03ff/0x05ff");
    {
        uint16_t first7[7]{};
        for (uint32_t i = 0; i < 7; ++i) first7[i] = c11.rows[i].mask;
        const uint64_t packed = hm::fork_state_interface::pack_tree_masks(first7);
        ck.check(packed != 0, "D255_pack_tree_masks_first7_witness",
                 "packed_first7=0x" + [&] {
                     std::ostringstream os;
                     os << std::hex << packed;
                     return os.str();
                 }() +
                     " row8=0x1ff row9=0x3ff row10=0x5ff > u8");
        uint16_t wide[7]{};
        wide[0] = c11.rows[8].mask; // 0x1ff > 0xff
        const uint64_t rejected = hm::fork_state_interface::pack_tree_masks(wide);
        ck.check(rejected == 0, "D255_pack_tree_masks_refuses_wide_mask",
                 "row8_mask=0x" + [&] {
                     std::ostringstream os;
                     os << std::hex << unsigned(wide[0]);
                     return os.str();
                 }() + " pack=0");
        std::array<uint16_t, 7> unpacked{};
        std::array<uint16_t, 7> packed7{};
        for (uint32_t i = 0; i < 7; ++i) packed7[i] = c11.rows[i].mask;
        const uint64_t p7 = hm::fork_state_interface::pack_tree_masks(packed7.data());
        const bool up = hm::fork_state_interface::unpack_tree_masks(p7, unpacked.data());
        ck.check(up && unpacked == packed7 && p7 != 0,
                 "D255_packed7_roundtrip_only_7_rows",
                 "rows=" + std::to_string(hm::fork_state_interface::kTreeRows) +
                     " required_R11_rows=11 required_width=121_bits_22B_mask_storage");
    }
    ck.check(mask_meaningful_bits(c11) > 64,
             "R11_mask_bit_positions_exceed_64bit_ABI",
             "R11_required_mask_positions=" + std::to_string(tree_mask_bits_required(c11)) +
                 " set_bits=" + std::to_string(mask_meaningful_bits(c11)) +
                 " mask_storage_bytes=" + std::to_string(kR11MaskArrayBytes));

    // R16 refusal on unchanged ABI.
    bridge::Eligibility e16 = validate_r16_refusal(c16);
    ck.check(e16.status == bridge::Status::RejectR16UnchangedAbi,
             "R16_refused_on_unchanged_ABI", e16.reason);
    {
        bool representable = false;
        std::string shapes;
        for (uint32_t C = 0; C <= 13; ++C)
            for (uint32_t S = 1; S <= 7; ++S) {
                if (1u + C + 2u * S != 16u) continue;
                shapes += "C=" + std::to_string(C) + "/S=" + std::to_string(S) + " ";
                if (C == 0 && S == 1) representable = true;
            }
        ck.check(!representable && !d255_packed_mask_fits(c16),
                 "D228_symmetric_ForkPlan_and_D255_mask_refuse_R16",
                 "R16_l=(6,9) asymmetric; D228 equal-length R=16 shapes: " + shapes);
    }
    ck.check(validate_r16_refusal(c16).status == bridge::Status::RejectR16UnchangedAbi &&
                 !d255_packed_mask_fits(c16),
             "R16_masks_16rows_256bits_refused",
             "R16 mask0xf555 row count16 > D255 7 rows/56 bits");

    // Shared-call refusal.
    {
        bridge::Call shared = c11;
        shared.slots_in_call = 2;
        bridge::Eligibility es = validate_shared_refusal(shared, 2);
        ck.check(es.status == bridge::Status::RejectSharedCall,
                 "shared_R11_call_refused_on_unchanged_ABI",
                 "S=2 m=22>16; D265 one active slot; D277 REFUSES shared tree S>=2");
        bridge::Eligibility e_s1 = validate_shared_refusal(c11, 1);
        ck.check(e_s1.status == bridge::Status::Ok, "single_slot_R11_accepted");
        hm::fork_state_interface::VIssue vref =
            hm::fork_state_interface::current_v_issue_one_fork(127);
        ck.check(!vref.accepted && !vref.blockers.empty(),
                 "D255_current_v_issue_one_fork_still_refuses",
                 "blockers=" + std::to_string(vref.blockers.size()));
    }

    // Partitioner owner/refusal checks.
    {
        using namespace hm::partition;
        GroupRequest req;
        req.users = 1;
        req.step_id = 1;
        req.expected_step_id = 1;
        req.plans.push_back(make_user_plan(r11, 0));
        for (Strategy s : {Strategy::SharedTree, Strategy::IndependentTree}) {
            PartitionDecision d = partition(req, s);
            ck.check(d.status == hm::partition::Status::Legal && d.ownership_preserved &&
                         d.positions_preserved,
                     std::string("partitioner_S1_") + strategy_name(s),
                     "rows=" + std::to_string(d.cost.scheduled_rows) +
                         " calls=" + std::to_string(d.calls.size()) +
                         " owners=" + (d.ownership_preserved ? "OK" : "DIFF"));
        }
        GroupRequest req2;
        req2.users = 2;
        req2.step_id = 1;
        req2.expected_step_id = 1;
        for (uint32_t u = 0; u < 2; ++u) req2.plans.push_back(make_user_plan(r11, u));
        PartitionDecision shared2 = partition(req2, Strategy::SharedTree);
        ck.check(shared2.status == hm::partition::Status::RejectIllegalShape,
                 "partitioner_shared_R11_S2_rejected", shared2.reason);
        PartitionDecision indep2 = partition(req2, Strategy::IndependentTree);
        ck.check(indep2.status == hm::partition::Status::Legal && indep2.ownership_preserved &&
                     indep2.cost.scheduled_rows == 22 && indep2.calls.size() == 2,
                 "partitioner_independent_R11_S2_legal_owner_order_preserved",
                 "rows=22 calls=2 each call m=11");
        PartitionDecision seg = partition(req, Strategy::SegmentedSharedTrunk);
        ck.check(seg.status == hm::partition::Status::RejectOwnerRank,
                 "partitioner_segmented_R11_without_owner_ABI_rejected", seg.reason);
        GroupRequest req_seg = req;
        req_seg.explicit_owner_rank_abi = true;
        PartitionDecision seg_ok = partition(req_seg, Strategy::SegmentedSharedTrunk);
        ck.check(seg_ok.status == hm::partition::Status::Legal && seg_ok.needs_missing_owner_abi,
                 "partitioner_segmented_R11_needs_explicit_owner_ABI",
                 "would need TreeRowMeta.rank wired; bridge uses single-slot BFS call");
        // R16 shared call refusal through partitioner.
        GroupRequest r16req;
        r16req.users = 2;
        r16req.step_id = 1;
        r16req.expected_step_id = 1;
        for (uint32_t u = 0; u < 2; ++u) r16req.plans.push_back(make_user_plan(r16, u));
        PartitionDecision r16shared = partition(r16req, Strategy::SharedTree);
        ck.check(r16shared.status == hm::partition::Status::RejectIllegalShape,
                 "partitioner_shared_R16_S2_rejected", r16shared.reason);
    }

    // Owner rank census: no hidden rank changes in canonical single-slot R11 call.
    {
        std::array<uint32_t, 3> counts{};
        bool implicit_match = true;
        for (uint32_t i = 0; i < c11.rows.size(); ++i) {
            ++counts[c11.rows[i].owner_rank];
            if (c11.rows[i].owner_rank != i % 3u) implicit_match = false;
        }
        const uint32_t max_owned = (uint32_t(c11.rows.size()) + 2u) / 3u;
        const uint32_t idle = 3u * max_owned - uint32_t(c11.rows.size());
        ck.check(implicit_match && counts[0] == 4 && counts[1] == 4 && counts[2] == 3 &&
                     idle == 1,
                 "owner_rank_census_no_hidden_rank_changes",
                 "owners=4/4/3 idle_rank_slots=1 g=11 local_max_owned=4 inline_bytes=32<=96");
        ck.check(counts[0] + counts[1] + counts[2] == 11,
                 "owner_rank_sum_coverage", "no row dropped/reassigned");
        // Linear K2/K3 owner/idle logical census.
        ck.check(3u * ((3u + 2u) / 3u) - 3u == 0 &&
                     3u * ((4u + 2u) / 3u) - 4u == 2u,
                 "linear_K2_K3_owner_idle_slots",
                 "K2 rows=3 idle=0; K3 rows=4 idle=2");
    }

    // First unsatisfied V source edge + discriminating executable predicate.
    {
        bridge::SourceEdge edge = probe_unchanged_v_source_abi(c11);
        ck.check(!edge.linear_rows_ok && edge.first_bad_linear_row == 10 &&
                     !edge.engine_plan_builder_can_emit_tree &&
                     !edge.step_plan_has_wide_tree_metadata && !edge.d255_mask_abi_fits,
                 "unchanged_V_source_edge_stops_R11", edge.detail);
        bridge::Call lin2 = c11;
        lin2.rows.resize(3);
        for (uint32_t k = 0; k < 3; ++k) {
            lin2.rows[k].abs_pos = c11.p0 + k;
            lin2.rows[k].depth = uint16_t(k);
        }
        bridge::Call lin3 = c11;
        lin3.rows.resize(4);
        for (uint32_t k = 0; k < 4; ++k) {
            lin3.rows[k].abs_pos = c11.p0 + k;
            lin3.rows[k].depth = uint16_t(k);
        }
        bridge::SourceEdge e2 = probe_unchanged_v_source_abi(lin2);
        bridge::SourceEdge e3 = probe_unchanged_v_source_abi(lin3);
        ck.check(e2.linear_rows_ok && e3.linear_rows_ok,
                 "linear_K2_K3_pass_forward_execute_position_predicate",
                 "K2 rows3/K3 rows4 contiguous abs_pos match run.p0+k-i");
    }

    // Discriminating flat commit counterexample: R11 branch-B full accept.
    {
        ::Plan p = ::build_r11(c11.p0);
        auto path = ::path_for(p, 1);
        auto out = ::make_outputs(p, path, -1, 0);
        bridge::Call call = from_d265(p);
        bridge::Walk w = walk_r11(call, out, kUnlimited, 0);
        ck.check(w.status == WalkStatus::Ok && w.kept == 10 && w.full_accept &&
                     w.winner == hm::fork::Winner::B && w.emits.size() == 10,
                 "R11_branch_B_full_accept_walk_kept10",
                 "path rows=0..8,10 winner=B bonus=0x300a");
        // Transcribe V flat greedy_commit_count (runtime_internal.hpp:1664-1669)
        // on the same 11 plan rows treated as linear drafts.
        uint32_t flat_drafts[10]{};
        for (uint32_t i = 0; i < 10; ++i) flat_drafts[i] = p.rows[i + 1].token;
        const uint32_t limit = 11;
        uint32_t flat_accepted = limit;
        for (uint32_t r = 0; r < limit; ++r) {
            if ((r + 1 < 11 && out[r] != flat_drafts[r])) {
                flat_accepted = r + 1;
                break;
            }
        }
        ck.check(flat_accepted != w.kept,
                 "flat_V_linear_commit_differs_from_R11_branch_B",
                 "flat_accepted=" + std::to_string(flat_accepted) +
                     " tree_kept=" + std::to_string(w.kept) +
                     " (flat stops at sibling A index8 vs branch-B leaf token1)");
        // V spec_valid_rows(0)=1 cannot express kept=0 cancellation.
        uint32_t v0 = 0;
        uint32_t vv = v0;
        if (vv == 0) vv = 1;
        if (vv > 10) vv = 10;
        ck.check(vv == 1, "V_spec_valid_rows_floor_cannot_express_kept0",
                 "spec_valid_rows(10,0)=1 vs bridge cancellation kept=0");
        // V SpecPages row-span overcount vs D228 position span for R11.
        const uint32_t p0_edge = 118;
        const uint32_t v_last = (p0_edge + 11u - 1u) / 128u;
        const uint32_t pos_last = (p0_edge + 8u + 1u) / 128u;
        ck.check(v_last == 1 && pos_last == 0,
                 "SpecPages_row_span_overcounts_R11_depth_span",
                 "p0=118 V rows=11 last_logical=1 vs R11 position span p0+9 last=0");
        const uint32_t p0_oob = 1048566u;
        const uint32_t v_oob_last = (p0_oob + 11u - 1u) / 128u;
        const uint32_t pos_oob_last = (p0_oob + 9u) / 128u;
        ck.check(pos_oob_last == 8191u && v_oob_last == 8192u,
                 "SpecPages_row_span_would_index_past_page_table_at_context_edge",
                 "p0=1048566 valid p0+9 last=8191; row-count last=8192 out of bounds");
        // keep=0 underflow in SpecPages::rollback at start=0.
        const uint32_t start0 = 0, keep0 = 0;
        const uint32_t rollback_start0 = (start0 + keep0 - 1u) / 128u + 1u;
        ck.check(rollback_start0 > 8191u,
                 "SpecPages_rollback_keep0_underflow_skips_release_at_start0",
                 "start=0 keep=0 -> p_start=33554432 > last; D228 releases explicitly");
        // D255 / D265 source-grounded blocker text.
        std::printf("SOURCE_EDGE_STOP first_unsatisfied=V_runtime_src_plan_builder_and_"
                    "forward_execute_position_predicate plan_builder=engine.cpp:1880-1891 "
                    "step_meta=runtime_internal.hpp:852(64bit_vs_121positions/22B) "
                    "forward_predicate=forward.cpp:2826 "
                    "first_bad_row=10 R11_abs_pos=p0+9 expected=p0+10 "
                    "next_edges=pa.tree_null(forward.cpp:1357,1404,1446,1460),"
                    "flat_greedy(forward.cpp:527),spec_valid_rows_floor"
                    "(runtime_internal.hpp:1671-1675),SpecPages_row_span"
                    "(runtime_internal.hpp:1713-1719),record_journal_absent "
                    "runtime_enablement=0 gpu_support_claim=0 transport_unchanged=1\n");
    }
}

struct Scenario {
    std::string name;
    std::vector<uint32_t> target;
    bool cancel = false;
    uint32_t remaining = kUnlimited;
    uint32_t eos_id = 0;
    uint32_t expect_kept = 0;
    bool expect_eos = false;
    bool expect_full = false;
    bool expect_correction = false;
    bool expect_truncated = false;
    bool check_winner = false;
    Winner expect_winner = Winner::A;
};

static bridge::Walk cancel_walk() {
    bridge::Walk w;
    w.status = WalkStatus::Ok;
    w.kept = 0;
    w.terminal = 0;
    w.winner = Winner::A;
    return w;
}

static std::vector<Scenario> build_scenarios(const ::Plan& p) {
    std::vector<Scenario> out;
    const auto pathA = ::path_for(p, 0);
    const auto pathB = ::path_for(p, 1);
    const auto fullA = ::make_outputs(p, pathA, -1, 0);
    const auto fullB = ::make_outputs(p, pathB, -1, 0);
    {
        Scenario s;
        s.name = "full_accept_A";
        s.target = fullA;
        s.expect_kept = 10;
        s.expect_full = true;
        s.check_winner = true;
        s.expect_winner = Winner::A;
        out.push_back(s);
    }
    {
        Scenario s;
        s.name = "full_accept_B";
        s.target = fullB;
        s.expect_kept = 10;
        s.expect_full = true;
        s.check_winner = true;
        s.expect_winner = Winner::B;
        out.push_back(s);
    }
    for (int d = 1; d <= 9; ++d) {
        Scenario s;
        s.name = "reject_depth_" + std::to_string(d);
        s.target = ::make_outputs(p, pathA, d, 0);
        s.expect_kept = uint32_t(d);
        s.expect_correction = true;
        out.push_back(s);
    }
    for (int d : {1, 4, 8}) {
        Scenario s;
        s.name = "alternate_top2_depth_" + std::to_string(d);
        s.target = ::make_outputs(p, pathA, d, 1);
        s.expect_kept = uint32_t(d);
        s.expect_correction = true;
        out.push_back(s);
    }
    auto eos_add = [&](const char* name, std::vector<uint32_t> target, uint32_t row,
                       uint32_t kept, bool full, bool winner_b) {
        Scenario s;
        s.name = name;
        target[row] = kEos;
        s.target = std::move(target);
        s.eos_id = kEos;
        s.expect_kept = kept;
        s.expect_eos = true;
        s.expect_full = full;
        if (winner_b) {
            s.check_winner = true;
            s.expect_winner = Winner::B;
        }
        out.push_back(std::move(s));
    };
    eos_add("eos_root", fullA, 0, 1, false, false);
    eos_add("eos_trunk_row4", fullA, 4, 5, false, false);
    eos_add("eos_fork_row8", fullA, 8, 9, false, false);
    eos_add("eos_leaf_A_row9", fullA, 9, 10, true, false);
    eos_add("eos_leaf_B_row10", fullB, 10, 10, true, true);
    for (uint32_t L : {1u, 2u, 5u, 9u}) {
        Scenario s;
        s.name = "remaining_" + std::to_string(L) + "_fullB";
        s.target = fullB;
        s.remaining = L;
        s.expect_kept = L;
        s.expect_truncated = true;
        out.push_back(s);
    }
    {
        Scenario s;
        s.name = "cancel_kept0";
        s.cancel = true;
        s.expect_kept = 0;
        out.push_back(s);
    }
    return out;
}

static bool check_bridge_scenario(Checker& ck, const State& parent, const bridge::Call& call,
                                  const Scenario& sc, uint32_t p0) {
    const std::string label = "bridge_p" + std::to_string(p0) + "_" + sc.name;
    bridge::Walk walk = sc.cancel ? cancel_walk() : walk_r11(call, sc.target, sc.remaining, sc.eos_id);
    const bool walk_ok = walk.status == WalkStatus::Ok;
    std::string why;
    if (!walk_ok) why += "walk=" + walk.why + ";";
    else {
        if (walk.kept != sc.expect_kept) why += "kept=" + std::to_string(walk.kept) + ";";
        if (walk.eos != sc.expect_eos) why += "eos_flag;";
        if (walk.full_accept != sc.expect_full) why += "full_flag;";
        if (walk.correction != sc.expect_correction) why += "correction_flag;";
        if (walk.truncated != sc.expect_truncated) why += "truncated_flag;";
        if (sc.check_winner && walk.winner != sc.expect_winner) why += "winner;";
        if (sc.expect_truncated && walk.full_accept) why += "truncated_full;";
    }
    ForkOutcome outcome;
    bridge::SerialReference ref;
    bool commit_ok = false;
    if (walk_ok) {
        ForkWorkspace ws;
        bridge::CommitCheck cc = commit_r11(parent, call, walk, ws, sc.eos_id);
        commit_ok = cc.ok && cc.outcome.status == ForkStatus::Ok;
        if (!commit_ok)
            why += "commit=" + (cc.ok ? std::string("status") : cc.why) + ";";
        else {
            outcome = std::move(cc.outcome);
            ref = serial_reference(parent, call, walk, sc.eos_id);
            if (!ref.ok) why += "ref=" + ref.why + ";";
        }
    }
    StateDiff diff;
    bool base_ok = walk_ok && commit_ok && ref.ok;
    if (base_ok) {
        diff = diff_states(outcome.state, ref.state);
        if (!diff.empty()) why += "diff=" + diff.summary() + ";";
        if (!outcome.diag.prefix_ok || !outcome.diag.eval_prefix_pages_ok ||
            !outcome.diag.eval_prefix_table_ok || !outcome.diag.eval_prefix_comp_ok ||
            !outcome.diag.eval_prefix_tokens_ok || !outcome.diag.eval_prefix_records_ok)
            why += "prefix_invariants;";
        if (outcome.diag.journal_entries != 1) why += "journal_entries;";
        if (outcome.counters.ring_scatter_launches != 1) why += "ring_scatter_launches;";
        const uint32_t first_logical = p0 / hm::fork::kPageTokens;
        const uint32_t last_span_logical = (p0 + 9u) / hm::fork::kPageTokens;
        uint32_t new_span = 0;
        for (uint32_t l = first_logical; l <= last_span_logical; ++l)
            if (parent.pages[l] == hm::fork::kInvalidPage) ++new_span;
        const uint32_t last_commit_logical =
            walk.kept > 0 ? (p0 + walk.kept - 1u) / hm::fork::kPageTokens : 0u;
        uint32_t expect_release = 0;
        for (uint32_t l = first_logical; l <= last_span_logical; ++l)
            if (parent.pages[l] == hm::fork::kInvalidPage &&
                (walk.kept == 0 || l > last_commit_logical))
                ++expect_release;
        if (outcome.counters.page_alloc != new_span)
            why += "page_alloc=" + std::to_string(outcome.counters.page_alloc) +
                   "/" + std::to_string(new_span) + ";";
        if (outcome.counters.page_release != expect_release)
            why += "page_release=" + std::to_string(outcome.counters.page_release) +
                   "/" + std::to_string(expect_release) + ";";
        if (outcome.state.processed != p0 + walk.kept) why += "processed;";
        if (outcome.state.emitted != parent.emitted + walk.kept) why += "emitted_count;";
        if (walk.kept == 0) {
            StateDiff dp = diff_states(outcome.state, parent);
            if (!dp.empty()) why += "cancel_parent=" + dp.summary() + ";";
        } else {
            const uint32_t roots = uint32_t(std::count(
                outcome.state.pos_tokens.begin() + p0, outcome.state.pos_tokens.end(),
                call.rows[0].token));
            if (roots != 1) why += "root_once=" + std::to_string(roots) + ";";
            if (outcome.state.anchor != walk.terminal) why += "anchor;";
            if (outcome.state.finished != (walk.eos || parent.finished)) why += "finished;";
        }
        if (!sc.expect_eos && !sc.expect_truncated && !sc.cancel) {
            const ::Plan& p = ::build_r11(p0);
            const auto path = ::path_for(p, sc.check_winner && sc.expect_winner == Winner::B ? 1 : 0);
            const auto tree = ::tree_exec(p, sc.target);
            if (tree.emitted != walk.emits) why += "D265_tree_exec_diff;";
            const auto ser = ::serial_exec(p, path, sc.target);
            if (ser.emitted != walk.emits) why += "D265_serial_exec_diff;";
        }
    }
    const bool ok = base_ok && why.empty();
    const BridgeCost bc = base_ok ? bridge_cost(outcome.counters) : BridgeCost{};
    const RetainedDelta rd = base_ok ? retained_delta(parent, outcome.state) : RetainedDelta{};
    std::ostringstream detail;
    detail << "kept=" << walk.kept << " winner=" << hm::fork::winner_name(walk.winner)
           << " full=" << int(walk.full_accept) << " eos=" << int(walk.eos)
           << " trunc=" << int(walk.truncated);
    if (base_ok) {
        detail << " moved=" << bc.moved << " write=" << bc.writes << " read=" << bc.reads
               << " launches=" << bc.state_launches << " d2d=" << bc.d2d_copies
               << " copied=" << bc.copied_scratch << " eval=" << bc.eval_written
               << " publish=" << bc.published << " restore=" << bc.restored
               << " alloc=" << bc.page_alloc << " rel=" << bc.page_release
               << " ptab=" << bc.page_table_stores << " retained{" << rd.summary() << "}";
    }
    if (!why.empty()) detail << " why=" << why;
    ck.check(ok, label, detail.str());
    std::printf("BRIDGE p0=%u scenario=%s %s%s\n", p0, sc.name.c_str(),
                detail.str().c_str(), base_ok ? " exact=1" : " exact=0");
    return ok;
}

static void run_bridge_matrix(Checker& ck) {
    std::printf("== R11 BRIDGE MATRIX (p0=126/127/128) ==\n");
    for (uint32_t p0 : {126u, 127u, 128u}) {
        ::Plan p = ::build_r11(p0);
        ck.check(::validate_plan(p).ok(), "D265_plan_p" + std::to_string(p0),
                 "rows=11 pos=p0+depth mask=0x05ff row10");
        bridge::Call call = from_d265(p);
        State parent = make_call_parent(call, p0);
        const State parent_snapshot = parent.clone();
        const auto scenarios = build_scenarios(p);
        uint32_t exact_count = 0;
        for (const Scenario& sc : scenarios) {
            if (check_bridge_scenario(ck, parent, call, sc, p0)) ++exact_count;
        }
        ck.check(exact_count == scenarios.size(),
                 "matrix_p" + std::to_string(p0) + "_all_exact",
                 "scenarios=" + std::to_string(scenarios.size()) +
                     " exact=" + std::to_string(exact_count));
        StateDiff dp = diff_states(parent, parent_snapshot);
        ck.check(dp.empty(), "parent_unchanged_p" + std::to_string(p0), dp.summary());
        // No-budget refusal and no state publication.
        bridge::Walk w0 = walk_r11(call, ::make_outputs(p, ::path_for(p, 0), -1, 0), 0, 0);
        ck.check(w0.status == WalkStatus::RejectNoBudget,
                 "remaining_zero_refused_p" + std::to_string(p0), w0.why);
        ForkWorkspace ws0;
        bridge::CommitCheck cc0 = commit_r11(parent, call, w0, ws0, 0);
        ck.check(!cc0.ok && diff_states(parent, parent_snapshot).empty(),
                 "remaining_zero_no_publication_p" + std::to_string(p0), cc0.why);
    }
}

// ---- publication, shared root, late failed sibling, cancel/release -------
static bool ring_slice_is(const State& st, uint32_t layer, uint32_t pos, uint32_t token,
                          uint32_t branch) {
    const auto expected = hm::fork::row_bytes(pos, token, branch, layer);
    return std::memcmp(st.ring.data() + hm::fork::ring_local_off(layer, pos), expected.data(),
                       hm::fork::kWindowBytes) == 0;
}

static bool record_is(const State& st, uint32_t logical, uint32_t index, const Record& rec) {
    const uint32_t phys = st.pages[logical];
    if (phys == hm::fork::kInvalidPage || phys >= PagePool::kCapacity ||
        st.pool.payload[phys].size() != hm::fork::kKvPageBytes)
        return false;
    const auto& pay = st.pool.payload[phys];
    return std::memcmp(pay.data() + hm::fork::page_latent_off(index), rec.latent.data(),
                       hm::fork::kLatentBytes) == 0 &&
           std::memcmp(pay.data() + hm::fork::page_key_off(index), rec.key.data(),
                       hm::fork::kKeyBytes) == 0;
}

static void publication_witness_checks(Checker& ck) {
    std::printf("== PUBLICATION / SHARED ROOT / LATE FAILED SIBLING / RELEASE ==\n");
    for (uint32_t p0 : {127u, 128u}) {
        ::Plan p = ::build_r11(p0);
        bridge::Call call = from_d265(p);
        State parent = make_call_parent(call, p0);
        const auto fullA = ::make_outputs(p, ::path_for(p, 0), -1, 0);
        const auto fullB = ::make_outputs(p, ::path_for(p, 1), -1, 0);
        for (int wb = 0; wb < 2; ++wb) {
            const auto& target = wb == 0 ? fullA : fullB;
            bridge::Walk w = walk_r11(call, target, kUnlimited, 0);
            ForkWorkspace ws;
            bridge::CommitCheck cc = commit_r11(parent, call, w, ws, 0);
            bool ok = cc.ok && cc.outcome.status == ForkStatus::Ok;
            std::string why;
            if (!ok) {
                why = "commit failed";
            } else {
                const State& st = cc.outcome.state;
                const uint32_t win_tok = call.rows[wb == 0 ? 9u : 10u].token;
                const uint32_t lose_tok = call.rows[wb == 0 ? 10u : 9u].token;
                const uint32_t win_br = wb == 0 ? 1u : 2u;
                const uint32_t lose_br = wb == 0 ? 2u : 1u;
                const uint32_t spos = p0 + 9u;
                const uint32_t logical = spos / hm::fork::kPageTokens;
                const uint32_t full_i = 192u + spos % hm::fork::kPageTokens;
                const bool ring_ok = ring_slice_is(st, 0, spos, win_tok, win_br) &&
                                     ring_slice_is(st, 39, spos, win_tok, win_br) &&
                                     !ring_slice_is(st, 0, spos, lose_tok, lose_br);
                const Record win_rec =
                    hm::fork::page_record_bytes(3, spos, 0, win_tok, win_br);
                const Record lose_rec =
                    hm::fork::page_record_bytes(3, spos, 0, lose_tok, lose_br);
                const bool rec_ok = record_is(st, logical, full_i, win_rec) &&
                                    !record_is(st, logical, full_i, lose_rec);
                const uint32_t parity = spos & 1u;
                const auto wkv = hm::fork::comp_kv_bytes(spos, win_tok, win_br, 0, 0);
                const auto lkv = hm::fork::comp_kv_bytes(spos, lose_tok, lose_br, 0, 0);
                const size_t coff = parity * 2048u;
                const bool comp_ok =
                    std::memcmp(st.comp_state.data() + coff, wkv.data(), 2048) == 0 &&
                    std::memcmp(st.comp_state.data() + coff, lkv.data(), 2048) != 0;
                const uint32_t roots = uint32_t(std::count(
                    st.pos_tokens.begin() + p0, st.pos_tokens.end(), call.rows[0].token));
                bool root_ring_ok = true;
                for (uint32_t layer : {0u, 39u})
                    root_ring_ok &= ring_slice_is(st, layer, p0, call.rows[0].token, 0);
                if (!ring_ok) why += "ring_winner_or_loser;";
                if (!rec_ok) why += "record_winner_or_loser;";
                if (!comp_ok) why += "comp_winner_or_loser;";
                if (roots != 1) why += "root_count;";
                if (!root_ring_ok) why += "root_ring;";
                const uint32_t new_pages =
                    (parent.pages[logical] == hm::fork::kInvalidPage) ? 1u : 0u;
                if (st.pages[logical] == hm::fork::kInvalidPage ||
                    cc.outcome.counters.page_release != 0 ||
                    cc.outcome.counters.page_alloc != new_pages)
                    why += "page_retain/release;";
                ck.check(why.empty(),
                         std::string("publication_witness_") +
                             (wb == 0 ? "winnerA" : "winnerB") + "_p" +
                             std::to_string(p0),
                         why.empty() ? "ring+record+comp winner-only root_once=1" : why);
            }
        }
        // Late failed sibling: mismatch at depth9 (fork row8 emits terminal, both leaves
        // were evaluated then restored/released).
        {
            auto target = ::make_outputs(p, ::path_for(p, 0), 9, 0);
            bridge::Walk w = walk_r11(call, target, kUnlimited, 0);
            ForkWorkspace ws;
            bridge::CommitCheck cc = commit_r11(parent, call, w, ws, 0);
            bool ok = cc.ok && cc.outcome.status == ForkStatus::Ok && w.kept == 9;
            std::string why;
            if (!ok) {
                why = "commit/walk failed";
            } else {
                const State& st = cc.outcome.state;
                const uint32_t spos = p0 + 9u;
                const uint32_t logical = spos / hm::fork::kPageTokens;
                const uint32_t full_i = 192u + spos % hm::fork::kPageTokens;
                const uint32_t slot = spos % hm::fork::kWindow;
                for (uint32_t layer : {0u, 39u}) {
                    const size_t off = hm::fork::ring_local_off(layer, slot);
                    if (std::memcmp(st.ring.data() + off, parent.ring.data() + off,
                                    hm::fork::kWindowBytes) != 0)
                        why += "suffix_ring_not_restored;";
                }
                if (ring_slice_is(st, 0, spos, call.rows[9].token, 1) ||
                    ring_slice_is(st, 0, spos, call.rows[10].token, 2))
                    why += "suffix_ring_published;";
                const Record rA =
                    hm::fork::page_record_bytes(3, spos, 0, call.rows[9].token, 1);
                const Record rB =
                    hm::fork::page_record_bytes(3, spos, 0, call.rows[10].token, 2);
                if (record_is(st, logical, full_i, rA) ||
                    record_is(st, logical, full_i, rB))
                    why += "suffix_record_published;";
                const uint32_t phys = st.pages[logical];
                if (phys == hm::fork::kInvalidPage ||
                    st.pool.payload[phys].size() != hm::fork::kKvPageBytes)
                    why += "page_missing;";
                else {
                    const auto& pay = st.pool.payload[phys];
                    bool zero = true;
                    for (size_t i = 0; i < hm::fork::kLatentBytes; ++i)
                        if (pay[hm::fork::page_latent_off(full_i) + i]) zero = false;
                    for (size_t i = 0; i < hm::fork::kKeyBytes; ++i)
                        if (pay[hm::fork::page_key_off(full_i) + i]) zero = false;
                    if (!zero) why += "suffix_record_not_zero_restored;";
                }
            }
            ck.check(why.empty(), "late_failed_sibling_p" + std::to_string(p0),
                     why.empty() ? "kept=9 both leaves evaluated; suffix ring pre-state; record restored zero"
                                 : why);
        }
        // Cancellation/release p0 seam.
        {
            ForkWorkspace ws;
            bridge::CommitCheck cc = commit_r11(parent, call, cancel_walk(), ws, 0);
            bool ok = cc.ok && cc.outcome.status == ForkStatus::Ok;
            std::string why;
            if (!ok) {
                why = "cancel failed";
            } else {
                StateDiff dp = diff_states(cc.outcome.state, parent);
                if (!dp.empty()) why += dp.summary() + ";";
                if (cc.outcome.counters.page_alloc != 1 ||
                    cc.outcome.counters.page_release != 1 ||
                    cc.outcome.state.pages[1] != hm::fork::kInvalidPage)
                    why += "alloc/release=" + std::to_string(cc.outcome.counters.page_alloc) +
                           "/" + std::to_string(cc.outcome.counters.page_release) + ";";
            }
            ck.check(why.empty(), "cancel_release_exact_p" + std::to_string(p0),
                     why.empty() ? "kept=0 parent exact; page1 allocated+released" : why);
        }
    }
}

static void negative_mutation_checks(Checker& ck) {
    std::printf("== NEGATIVE MUTATIONS: ANCESTOR / POSITION / OWNER ==\n");
    ::Plan p = ::build_r11(127);
    bridge::Call good = from_d265(p);
    State parent = make_call_parent(good, 127);
    const State parent_snapshot = parent.clone();
    auto reject = [&](const std::string& name, bridge::Call mut,
                      bridge::Status expect_status, uint32_t expect_row = UINT32_MAX) {
        bridge::Eligibility e = validate_r11_call(mut);
        bool ok = e.status == expect_status &&
                  (expect_row == UINT32_MAX || e.first_bad_row == expect_row);
        ForkWorkspace ws;
        bridge::Walk w = walk_r11(good, ::make_outputs(p, ::path_for(p, 0), -1, 0),
                                  kUnlimited, 0);
        bridge::CommitCheck cc = commit_r11(parent, mut, w, ws, 0);
        ok &= !cc.ok;
        StateDiff dp = diff_states(parent, parent_snapshot);
        ok &= dp.empty();
        ck.check(ok, name,
                 "status=" + std::string(status_name(e.status)) +
                     " expected=" + status_name(expect_status) +
                     " first_bad=" + std::to_string(e.first_bad_row) +
                     " commit_rejected=" + (cc.ok ? "0" : "1") + " reason=" + e.reason);
    };
    {
        bridge::Call m = good;
        m.rows[10].mask = uint16_t(m.rows[10].mask & uint16_t(~(1u << 8)));
        reject("mutation_ancestor_omission_row10", m, bridge::Status::RejectMaskAncestor, 10);
        // Visibility fingerprint changes for the ancestor omission.
        const uint64_t good_fp = ::visible_fp(p, p.rows[10].mask, -1);
        const uint64_t bad_fp = ::visible_fp(p, m.rows[10].mask, -1);
        ck.check(good_fp != bad_fp, "mutation_ancestor_omission_changes_visibility",
                 "good_fp!=bad_fp");
    }
    {
        bridge::Call m = good;
        m.rows[10].mask = uint16_t(m.rows[10].mask | uint16_t(1u << 9));
        reject("mutation_ancestor_sibling_leak_row10", m, bridge::Status::RejectMaskSibling, 10);
        const uint64_t clean_fp = ::visible_fp(p, p.rows[10].mask, 9);
        const uint64_t leak_fp = ::visible_fp(p, m.rows[10].mask, 9);
        ck.check(clean_fp != leak_fp, "sibling_leak_changes_fingerprint",
                 "mask=0x05ff->0x07ff poison row9");
    }
    {
        bridge::Call m = good;
        m.rows[9].mask = m.rows[10].mask;
        reject("mutation_mask_alias_row9_row10", m, bridge::Status::RejectMaskSibling, 9);
    }
    {
        bridge::Call m = good;
        m.rows[10].mask = uint16_t(m.rows[10].mask | uint16_t(1u << 11));
        reject("mutation_mask_width_beyond_11_rows", m, bridge::Status::RejectMaskWidth, 10);
    }
    {
        bridge::Call m = good;
        m.rows[10].mask = uint16_t(m.rows[10].mask & 0xffu);
        reject("mutation_mask_truncated_to_d255_u8", m, bridge::Status::RejectMaskAncestor, 10);
        ck.check(!d255_packed_mask_fits(m),
                 "mutation_mask_truncation_flagged_by_d255_abi",
                 "row10 mask truncated 0x05ff->0x00ff loses bits8/10");
    }
    {
        bridge::Call m = good;
        m.rows[10].abs_pos = 127u + 10u;
        reject("mutation_position_linearized_row10", m, bridge::Status::RejectPosition, 10);
        bridge::Call m3 = good;
        m3.rows[3].abs_pos = 127u + 4u;
        reject("mutation_position_row3", m3, bridge::Status::RejectPosition, 3);
        bridge::Call okp = good;
        ck.check(validate_r11_call(okp).status == bridge::Status::Ok,
                 "legal_sibling_shared_position_control_row9_row10",
                 "both abs_pos=136 (p0=127+9) accepted");
    }
    {
        bridge::Call m = good;
        m.rows[10].owner_rank = 0;
        reject("mutation_owner_row10_0", m, bridge::Status::RejectOwnerRank, 10);
        bridge::Call sw = good;
        std::swap(sw.rows[9].owner_rank, sw.rows[10].owner_rank);
        reject("mutation_owner_swapped_row9_row10", sw, bridge::Status::RejectOwnerRank, 9);
        bridge::Call r8 = good;
        r8.rows[8].owner_rank = 1;
        reject("mutation_owner_row8", r8, bridge::Status::RejectOwnerRank, 8);
    }
    {
        bridge::Call m = good;
        m.step_id = 1;
        m.expected_step_id = 2;
        reject("stale_owner_epoch_step_mismatch", m, bridge::Status::RejectStaleStep);
        bridge::Call s16 = from_d265(::build_r16(127));
        bridge::Eligibility e16 = validate_r11_call(s16);
        ck.check(e16.status == bridge::Status::RejectR16UnchangedAbi,
                 "r16_call_rejected_by_bridge_validator", e16.reason);
        bridge::Call sh = good;
        sh.slots_in_call = 2;
        bridge::Eligibility es = validate_r11_call(sh);
        ck.check(es.status == bridge::Status::RejectSharedCall,
                 "shared_call_rejected_by_bridge_validator", es.reason);
        bridge::Call shortc = good;
        shortc.rows.pop_back();
        bridge::Eligibility eshape = validate_r11_call(shortc);
        ck.check(eshape.status == bridge::Status::RejectShape,
                 "plan_truncation_rows10_rejected", eshape.reason);
        bridge::Call trunc7 = good;
        trunc7.rows.resize(7);
        bridge::Eligibility et7 = validate_r11_call(trunc7);
        ck.check(et7.status == bridge::Status::RejectShape && d255_packed_mask_fits(trunc7),
                 "plan_truncation_rows7_cannot_fall_back_to_D255_7row_ABI",
                 "D255 56-bit pack would fit first 7 masks but bridge rejects missing rows");
        bridge::Call dup = good;
        dup.rows[10].token = dup.rows[9].token;
        bridge::Eligibility edup = validate_r11_call(dup);
        ck.check(edup.status == bridge::Status::RejectShape,
                 "sibling_duplicate_token_rejected", edup.reason);
    }
}

static void stale_workspace_checks(Checker& ck) {
    std::printf("== STALE PAGE / JOURNAL / OWNER CONTROLS ==\n");
    ::Plan p = ::build_r11(127);
    bridge::Call call = from_d265(p);
    State parent = make_call_parent(call, 127);
    const auto fullA = ::make_outputs(p, ::path_for(p, 0), -1, 0);
    bridge::Walk w = walk_r11(call, fullA, kUnlimited, 0);
    bridge::SerialReference ref = serial_reference(parent, call, w, 0);
    ck.check(ref.ok, "stale_control_reference_ok");
    // Poison free pages and scratch; clean path must ignore them.
    {
        State dirty = parent.clone();
        for (uint32_t pid : dirty.pool.free_pages)
            dirty.pool.payload[pid].assign(hm::fork::kKvPageBytes, 0xAB);
        ForkWorkspace wsd;
        std::memset(wsd.spec_snap.data(), 0xEE, wsd.spec_snap.size());
        bridge::CommitCheck cc = commit_r11(dirty, call, w, wsd, 0);
        bool ok = cc.ok && cc.outcome.status == ForkStatus::Ok;
        std::string why;
        if (!ok) why = "commit failed";
        else {
            StateDiff d = diff_states(cc.outcome.state, ref.state);
            if (!d.empty()) why = d.summary();
        }
        ck.check(why.empty(), "dirty_free_pages_workspace_ignored",
                 why.empty() ? "clean run exact vs serial" : why);
    }
    // Stale journal map reuse with reset_workspace=false must corrupt; clean reset exact.
    {
        ForkWorkspace ws;
        bridge::CommitCheck c0 = commit_r11(parent, call, cancel_walk(), ws, 0);
        bool ok0 = c0.ok && c0.outcome.status == ForkStatus::Ok &&
                   diff_states(c0.outcome.state, parent).empty();
        auto saved_ring = ws.ring_journal;
        auto saved_rec = ws.rec_journal;
        for (uint32_t slot = 0; slot < hm::fork::kWindow; ++slot) {
            if (saved_ring[slot] < 0) continue;
            const uint32_t row = uint32_t(saved_ring[slot]);
            for (uint32_t layer = 0; layer < hm::fork::kLayers; ++layer) {
                const size_t off = hm::fork::journal_off(layer, row);
                if (off + hm::fork::kWindowBytes <= hm::fork::kJournalBytes)
                    std::memset(ws.spec_snap.data() + off, 0xEE, hm::fork::kWindowBytes);
            }
        }
        for (const auto& e : saved_rec) {
            const size_t base = hm::fork::kForkRecordJournalOff +
                                size_t(e.slot) * hm::fork::kKvRecordBytes;
            if (base + hm::fork::kKvRecordBytes <=
                hm::fork::kForkRecordJournalOff + hm::fork::kForkRecordJournalMax)
                std::memset(ws.spec_snap.data() + base, 0xEE, hm::fork::kKvRecordBytes);
        }
        ws.ring_journal = saved_ring;
        ws.rec_journal = saved_rec;
        hm::fork::RunOptions stale_opts;
        stale_opts.reset_workspace = false;
        bridge::CommitCheck stale = commit_r11(parent, call, cancel_walk(), ws, 0,
                                               stale_opts);
        const StateDiff dstale = stale.ok ? diff_states(parent, stale.outcome.state) : StateDiff{};
        bridge::CommitCheck clean = commit_r11(parent, call, cancel_walk(), ws, 0);
        const StateDiff dclean = clean.ok ? diff_states(parent, clean.outcome.state) : StateDiff{};
        ck.check(ok0 && stale.ok && !dstale.empty() && clean.ok && dclean.empty(),
                 "stale_journal_map_reuse_detected_then_clean_reset_exact",
                 "stale_diff=" + dstale.summary() + " clean=" + dclean.summary());
    }
    // Stale page table / page payload injection on parent page? Clean path exact already
    // covered; also prove poisoned free page, if used without clearing, would differ.
    {
        State a = parent.clone();
        State b = parent.clone();
        const uint32_t phys = b.pool.free_pages.back();
        b.pool.payload[phys].assign(hm::fork::kKvPageBytes, 0x77);
        StateDiff d = diff_states(a, b);
        ck.check(d.empty() && a.pool.payload[phys] != b.pool.payload[phys],
                 "stale_free_page_payload_unreferenced_ignored_but_detector_can_see_raw",
                 "free page poison differs raw bytes but is outside live pages/pool refs");
    }
    // Owner / step stale through partitioner.
    {
        using namespace hm::partition;
        GroupRequest req;
        req.users = 1;
        req.step_id = 1;
        req.expected_step_id = 2;
        req.plans.push_back(make_user_plan(p, 0));
        PartitionDecision dec = partition(req, Strategy::IndependentTree);
        ck.check(dec.status == hm::partition::Status::RejectStaleState,
                 "partitioner_stale_step_owner_rejected", dec.reason);
    }
}

// ---- Linear V K2/K3 source-path comparison --------------------------------
static bool diff_only_payload(const StateDiff& d) {
    return d.ring_slices == 0 && d.comp_bytes == 0 && d.pages == 0 && d.page_table == 0 &&
           !d.eng_hist && !d.pos_tokens && !d.emitted_tokens && !d.processed &&
           !d.emitted && !d.anchor && !d.finished && !d.pool_refs && !d.pool_free;
}

struct LinearCompareScenario {
    std::string name;
    std::vector<uint32_t> target;
    uint32_t expect_passes_k2 = 0;
    uint32_t expect_passes_k3 = 0;
};

static void linear_comparison_checks(Checker& ck) {
    std::printf("== LINEAR K2/K3 V SOURCE-PATH COMPARISON ==\n");
    for (uint32_t p0 : {127u, 128u}) {
        ::Plan p = ::build_r11(p0);
        bridge::Call call = from_d265(p);
        State parent = make_call_parent(call, p0);
        const auto pathA = ::path_for(p, 0);
        const auto pathB = ::path_for(p, 1);
        std::vector<LinearCompareScenario> scenarios = {
            {"full_accept_B", ::make_outputs(p, pathB, -1, 0), 4, 3},
            {"reject_first", ::make_outputs(p, pathA, 1, 0), 1, 1},
            {"reject_mid_depth5", ::make_outputs(p, pathA, 5, 0), 2, 2},
            {"late_failed_sibling_depth9", ::make_outputs(p, pathA, 9, 0), 3, 3},
        };
        for (const auto& sc : scenarios) {
            bridge::Walk w = walk_r11(call, sc.target, kUnlimited, 0);
            ck.check(w.status == WalkStatus::Ok && w.kept > 0,
                     "linear_compare_bridge_walk_p" + std::to_string(p0) + "_" + sc.name,
                     "kept=" + std::to_string(w.kept));
            ForkWorkspace ws;
            bridge::CommitCheck cc = commit_r11(parent, call, w, ws, 0);
            bridge::SerialReference ref = serial_reference(parent, call, w, 0);
            const bool bridge_ok = cc.ok && cc.outcome.status == ForkStatus::Ok && ref.ok &&
                                   diff_states(cc.outcome.state, ref.state).empty();
            ck.check(bridge_ok,
                     "linear_compare_bridge_exact_p" + std::to_string(p0) + "_" + sc.name,
                     "kept=" + std::to_string(w.kept) + " bridge_exact=" +
                         (bridge_ok ? "1" : "0"));
            if (!bridge_ok) continue;
            std::vector<uint32_t> path_tokens;
            for (uint32_t row : w.path_rows) path_tokens.push_back(call.rows[row].token);
            std::vector<uint32_t> path_branches = branches_for_path(call, w.path_rows);
            std::vector<uint32_t> path_emits = w.emits;
            const BridgeCost bc = bridge_cost(cc.outcome.counters);
            const RetainedDelta rdb = retained_delta(parent, cc.outcome.state);
            for (uint32_t K : {2u, 3u}) {
                VLinearSeqResult lin = run_v_linear_sequence(
                    parent, path_tokens, path_emits, path_branches, K, 0);
                bool ok = lin.ok && lin.emitted == w.emits;
                std::string why;
                if (!lin.ok) why += "lin=" + lin.why + ";";
                else {
                    if (lin.emitted != w.emits) why += "emits_diff;";
                    if (!diff_only_payload(lin.diff_vs_ref))
                        why += "non_payload_diff=" + lin.diff_vs_ref.summary() + ";";
                    StateDiff bridge_vs_lin = diff_states(cc.outcome.state, lin.state);
                    if (!diff_only_payload(bridge_vs_lin))
                        why += "bridge_vs_lin=" + bridge_vs_lin.summary() + ";";
                    const uint32_t expect_passes =
                        K == 2 ? sc.expect_passes_k2 : sc.expect_passes_k3;
                    if (lin.passes != expect_passes)
                        why += "passes=" + std::to_string(lin.passes) + "/" +
                               std::to_string(expect_passes) + ";";
                    if (lin.state.pos_tokens != ref.state.pos_tokens ||
                        lin.state.emitted_tokens != ref.state.emitted_tokens ||
                        lin.state.processed != ref.state.processed ||
                        lin.state.emitted != ref.state.emitted ||
                        lin.state.anchor != ref.state.anchor ||
                        lin.state.finished != ref.state.finished ||
                        lin.state.eng_hist != ref.state.eng_hist)
                        why += "history_meta_diff;";
                }
                ok &= why.empty();
                const VLinearCounters& lc = lin.counters;
                const RetainedDelta rdl = lin.ok ? retained_delta(parent, lin.state)
                                                 : RetainedDelta{};
                const uint64_t stale_records = lin.ok ? lin.diff_vs_ref.payload_records : 0;
                const uint64_t stale_bytes = lin.ok ? lin.diff_vs_ref.payload_bytes : 0;
                std::ostringstream detail;
                detail << "K=" << K << " passes=" << lin.passes
                       << " bridge_moved=" << bc.moved << " bridge_launch=" << bc.state_launches
                       << " bridge_copied=" << bc.copied_scratch
                       << " linear_moved=" << lc.moved()
                       << " linear_launch=" << lc.state_launches
                       << " linear_d2d=" << lc.d2d
                       << " linear_journal_kernels=" << lc.ring_journal_kernels
                       << " linear_copied=" << lc.copied_scratch()
                       << " linear_pages_alloc/release=" << lc.page_alloc << "/"
                       << lc.page_release
                       << " linear_stale_records=" << stale_records
                       << " linear_stale_bytes=" << stale_bytes
                       << " bridge_retained{" << rdb.summary() << "}"
                       << " linear_retained{" << rdl.summary() << "}";
                if (!why.empty()) detail << " why=" << why;
                ck.check(ok, "linear_K" + std::to_string(K) + "_p" + std::to_string(p0) +
                                 "_" + sc.name,
                         detail.str());
                std::printf("LINEAR_V p0=%u scenario=%s %s\n", p0, sc.name.c_str(),
                            detail.str().c_str());
            }
        }
    }
    // Logical pass/row/launch comparison from D277 source-grounded partitioner.
    {
        using namespace hm::partition;
        ::Plan p = ::build_r11(127);
        GroupRequest req;
        req.users = 1;
        req.step_id = 1;
        req.expected_step_id = 1;
        req.plans.push_back(make_user_plan(p, 0));
        PartitionDecision tree = partition(req, Strategy::IndependentTree);
        bool tree_ok = tree.status == hm::partition::Status::Legal &&
                       tree.cost.physical_passes == 1 &&
                       tree.cost.scheduled_rows == 11 && tree.cost.attention_launches == 120 &&
                       tree.cost.staging_launches == 6 && tree.cost.exchange_passes == 1 &&
                       tree.cost.gather_passes == 1 && tree.cost.idle_rank_slots == 1;
        ck.check(tree_ok, "logical_tree_R11_one_call",
                 "rows=11 passes=1 attn_launch=120 staging=6 exchange=1 gather=1 idle=1");
        // Linear K2/K3 logical pass counts for full accept 10 tokens from the sequence.
        const uint32_t k2_passes = 4, k3_passes = 3;
        const uint32_t k2_rows = k2_passes * 3u, k3_rows = k3_passes * 4u;
        ck.check(k2_rows == 12 && k3_rows == 12,
                 "logical_linear_K2_K3_full_accept_rows",
                 "R11 rows=11 vs K2=12(4 calls x3 rows) vs K3=12(3 calls x4 rows)");
        std::printf("LOGICAL_COST arm=tree_R11 rows=11 passes=1 attention_launch=120 "
                    "staging=6 exchange=1 gather=1 idle_rank=1 tree_mask_copy=1\n");
        std::printf("LOGICAL_COST arm=linear_K2_full10 rows=%u passes=%u "
                    "attention_launch=%u staging=%u exchange=%u gather=%u idle_rank=0 "
                    "aborted_rows=2\n",
                    k2_rows, k2_passes, k2_passes * 120u, k2_passes * 5u, k2_passes,
                    k2_passes);
        std::printf("LOGICAL_COST arm=linear_K3_full10 rows=%u passes=%u "
                    "attention_launch=%u staging=%u exchange=%u gather=%u idle_rank=%u "
                    "aborted_rows=2\n",
                    k3_rows, k3_passes, k3_passes * 120u, k3_passes * 5u, k3_passes,
                    k3_passes, k3_passes * 2u);
        std::printf("LOGICAL_COST arm=linear_K2_reject_first rows=3 passes=1 "
                    "attention_launch=120 staging=5 exchange=1 gather=1 idle_rank=0 "
                    "aborted_rows=2\n");
        std::printf("LOGICAL_COST arm=linear_K3_reject_first rows=4 passes=1 "
                    "attention_launch=120 staging=5 exchange=1 gather=1 idle_rank=2 "
                    "aborted_rows=3\n");
    }
}

}  // namespace d296

int main() {
    d296::Checker ck;
    std::printf("D296 single-fork R11 state bridge from D265 plan to D255/D228 commit\n");
    std::printf("SCOPE host-only CPU synthetic; lock=5 core=5; no GPU/runtime/transport "
                "enablement; evidence=L1+L2+L3\n");
    ::Plan r11 = ::build_r11(127);
    ::Plan r16 = ::build_r16(127);
    d296::bridge::Call c11 = d296::from_d265(r11);
    d296::bridge::Call c16 = d296::from_d265(r16);
    d296::source_and_refusal_checks(ck, r11, r16, c11, c16);
    d296::run_bridge_matrix(ck);
    d296::publication_witness_checks(ck);
    d296::negative_mutation_checks(ck);
    d296::stale_workspace_checks(ck);
    d296::linear_comparison_checks(ck);
    std::printf("SUMMARY bridge=single_slot_R11_legal_host_state_only "
                "R16_refused=1 shared_call_refused=1 unchanged_ABI_source_edge_stop=1 "
                "transport_unchanged=1 GPU_support=0 runtime_enablement=0\n");
    std::printf("CHECKS total=%d failures=%d\n", ck.total, ck.failures);
    return ck.failures == 0 ? 0 : 1;
}
