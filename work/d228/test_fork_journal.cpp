// D228 native C++ tests: fork journal at V's actual spec_snap offsets.
// Host CPU synthetic words only; no device, engine edit, or speed claim.
#include "fork_journal.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace hm::fork;

static int g_checks = 0;
static int g_failures = 0;

static void emit(const std::string& s) { std::cout << s << '\n'; }

static std::string pad_right(std::string s, size_t width) {
    if (s.size() < width) s.append(width - s.size(), ' ');
    return s;
}

static void check(const std::string& name, bool ok, const std::string& detail) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << pad_right(name, 62)
              << " " << detail << "\n";
}

static std::string fmt_u64(uint64_t v) {
    std::ostringstream os;
    os << v;
    return os.str();
}

// ---- state diff -----------------------------------------------------------
struct StateDiff {
    uint64_t ring_slices = 0;
    uint32_t ring_layer = 0;
    uint32_t ring_slot = 0;
    bool ring_first = false;
    uint64_t comp_bytes = 0;
    uint32_t comp_c = 0;
    uint32_t comp_off = 0;
    bool comp_first = false;
    uint64_t pages = 0;
    std::vector<uint32_t> pages_first;
    uint64_t page_table = 0;
    std::vector<uint32_t> page_table_first;
    uint64_t page_payload_records = 0;
    uint64_t page_payload_bytes = 0;
    std::string payload_first;
    bool eng_hist_diff = false;
    std::array<int64_t, 3> eng_a{};
    std::array<int64_t, 3> eng_b{};
    bool pos_tokens_diff = false;
    uint64_t pos_a = 0;
    uint64_t pos_b = 0;
    uint64_t pos_first = 0;
    bool emitted_tokens_diff = false;
    uint64_t emit_a = 0;
    uint64_t emit_b = 0;
    uint64_t emit_first = 0;
    bool processed_diff = false;
    uint32_t processed_a = 0;
    uint32_t processed_b = 0;
    bool emitted_diff = false;
    uint32_t emitted_a = 0;
    uint32_t emitted_b = 0;
    bool anchor_diff = false;
    uint32_t anchor_a = 0;
    uint32_t anchor_b = 0;
    bool finished_diff = false;
    bool finished_a = false;
    bool finished_b = false;

    bool empty() const {
        return ring_slices == 0 && comp_bytes == 0 && pages == 0 && page_table == 0 &&
               page_payload_records == 0 && !eng_hist_diff && !pos_tokens_diff &&
               !emitted_tokens_diff && !processed_diff && !emitted_diff &&
               !anchor_diff && !finished_diff;
    }

    std::string summary() const {
        if (empty()) return "exact";
        std::ostringstream os;
        bool first = true;
        auto add = [&](const std::string& key, const std::string& val) {
            if (!first) os << ",";
            os << key << "=" << val;
            first = false;
        };
        if (ring_slices) add("ring_slices", fmt_u64(ring_slices));
        if (comp_bytes) add("comp_bytes", fmt_u64(comp_bytes));
        if (pages) add("pages", fmt_u64(pages));
        if (page_table) add("page_table", fmt_u64(page_table));
        if (page_payload_records)
            add("page_payload_bytes", fmt_u64(page_payload_bytes) + "/" +
                                          fmt_u64(page_payload_records) + "recs");
        if (eng_hist_diff) add("eng_hist", "diff");
        if (pos_tokens_diff)
            add("pos_tokens", fmt_u64(pos_a) + "->" + fmt_u64(pos_b) + "@" +
                                  fmt_u64(pos_first));
        if (emitted_tokens_diff)
            add("emitted_tokens", fmt_u64(emit_a) + "->" + fmt_u64(emit_b) + "@" +
                                      fmt_u64(emit_first));
        if (processed_diff)
            add("processed", fmt_u64(processed_a) + "->" + fmt_u64(processed_b));
        if (emitted_diff)
            add("emitted", fmt_u64(emitted_a) + "->" + fmt_u64(emitted_b));
        if (anchor_diff)
            add("anchor", fmt_u64(anchor_a) + "->" + fmt_u64(anchor_b));
        if (finished_diff)
            add("finished", std::string(finished_a ? "1" : "0") + "->" +
                                (finished_b ? "1" : "0"));
        return os.str();
    }
};

static StateDiff diff_states(const State& a, const State& b) {
    StateDiff d;
    if (a.ring != b.ring) {
        for (uint32_t layer = 0; layer < kLayers; ++layer) {
            for (uint32_t slot = 0; slot < kWindow; ++slot) {
                const size_t off = ring_local_off(layer, slot);
                if (std::memcmp(a.ring.data() + off, b.ring.data() + off,
                                kWindowBytes) != 0) {
                    if (!d.ring_first) {
                        d.ring_first = true;
                        d.ring_layer = layer;
                        d.ring_slot = slot;
                    }
                    ++d.ring_slices;
                }
            }
        }
    }
    if (a.comp_state != b.comp_state) {
        for (uint32_t c = 0; c < 3; ++c) {
            const size_t base = size_t(c) * 8192;
            for (uint32_t off : {0u, 2048u, 4096u, 6144u}) {
                if (std::memcmp(a.comp_state.data() + base + off,
                                b.comp_state.data() + base + off, 2048) != 0) {
                    if (!d.comp_first) {
                        d.comp_first = true;
                        d.comp_c = c;
                        d.comp_off = off;
                    }
                    d.comp_bytes += 2048;
                }
            }
        }
    }
    for (uint32_t i = 0; i < uint32_t(kPageTableStride); ++i) {
        if (a.pages[i] != b.pages[i]) {
            if (d.pages_first.size() < 4) d.pages_first.push_back(i);
            ++d.pages;
        }
        if (a.page_table_dev[i] != b.page_table_dev[i]) {
            if (d.page_table_first.size() < 4) d.page_table_first.push_back(i);
            ++d.page_table;
        }
    }
    for (uint32_t l = 0; l < uint32_t(kPageTableStride); ++l) {
        const uint32_t ap = a.pages[l];
        const uint32_t bp = b.pages[l];
        if (ap == kInvalidPage && bp == kInvalidPage) continue;
        if (ap == kInvalidPage || bp == kInvalidPage) {
            d.page_payload_records += kPageRows;
            d.page_payload_bytes += kKvPageBytes;
            if (d.payload_first.empty())
                d.payload_first = std::string(ap == kInvalidPage ? "missing_page@" : "extra_page@") +
                                  fmt_u64(l);
            continue;
        }
        if (ap >= PagePool::kCapacity || bp >= PagePool::kCapacity ||
            a.pool.payload[ap].size() != kKvPageBytes ||
            b.pool.payload[bp].size() != kKvPageBytes) {
            d.page_payload_records += kPageRows;
            d.page_payload_bytes += kKvPageBytes;
            if (d.payload_first.empty()) d.payload_first = "missing_payload";
            continue;
        }
        if (ap == bp && a.pool.payload[ap] == b.pool.payload[bp]) continue;
        const auto& apay = a.pool.payload[ap];
        const auto& bpay = b.pool.payload[bp];
        for (uint32_t i = 0; i < kPageRows; ++i) {
            const bool lat_bad =
                std::memcmp(apay.data() + page_latent_off(i),
                            bpay.data() + page_latent_off(i), kLatentBytes) != 0;
            const bool key_bad =
                std::memcmp(apay.data() + page_key_off(i),
                            bpay.data() + page_key_off(i), kKeyBytes) != 0;
            if (lat_bad || key_bad) {
                ++d.page_payload_records;
                if (lat_bad) d.page_payload_bytes += kLatentBytes;
                if (key_bad) d.page_payload_bytes += kKeyBytes;
                if (d.payload_first.empty())
                    d.payload_first = "logical@" + fmt_u64(l) + ",rec@" + fmt_u64(i);
            }
        }
    }
    if (a.eng_hist != b.eng_hist) {
        d.eng_hist_diff = true;
        d.eng_a = a.eng_hist;
        d.eng_b = b.eng_hist;
    }
    if (a.pos_tokens != b.pos_tokens) {
        d.pos_tokens_diff = true;
        d.pos_a = a.pos_tokens.size();
        d.pos_b = b.pos_tokens.size();
        const size_t n = std::min(a.pos_tokens.size(), b.pos_tokens.size());
        size_t first = n;
        for (size_t i = 0; i < n; ++i)
            if (a.pos_tokens[i] != b.pos_tokens[i]) {
                first = i;
                break;
            }
        d.pos_first = first;
    }
    if (a.emitted_tokens != b.emitted_tokens) {
        d.emitted_tokens_diff = true;
        d.emit_a = a.emitted_tokens.size();
        d.emit_b = b.emitted_tokens.size();
        const size_t n = std::min(a.emitted_tokens.size(), b.emitted_tokens.size());
        size_t first = n;
        for (size_t i = 0; i < n; ++i)
            if (a.emitted_tokens[i] != b.emitted_tokens[i]) {
                first = i;
                break;
            }
        d.emit_first = first;
    }
    if (a.processed != b.processed) {
        d.processed_diff = true;
        d.processed_a = a.processed;
        d.processed_b = b.processed;
    }
    if (a.emitted != b.emitted) {
        d.emitted_diff = true;
        d.emitted_a = a.emitted;
        d.emitted_b = b.emitted;
    }
    if (a.anchor != b.anchor) {
        d.anchor_diff = true;
        d.anchor_a = a.anchor;
        d.anchor_b = b.anchor;
    }
    if (a.finished != b.finished) {
        d.finished_diff = true;
        d.finished_a = a.finished;
        d.finished_b = b.finished;
    }
    return d;
}

// ---- parents and serial oracle -------------------------------------------
static State build_parent(uint32_t p0) {
    State st;
    std::vector<uint32_t> prompt;
    prompt.reserve(p0);
    for (uint32_t q = 0; q < p0; ++q)
        prompt.push_back(uint32_t(((uint64_t(q) * 37u + 11u) % 7000u) + 10u));
    for (uint32_t q = 0; q < p0; ++q) {
        const uint32_t prev = q > 0 ? st.pos_tokens[q - 1] : 0u;
        write_position_state(st, q, prompt[q], 0u, prev, q > 0);
        st.pos_tokens.push_back(prompt[q]);
        eng_hist_step(st.eng_hist, eng_comp_id(prompt[q]));
        ++st.processed;
    }
    st.anchor = p0 > 0 ? prompt.back() : 0u;
    return st;
}

class ParentCache {
public:
    const State& get(uint32_t p0) {
        auto it = cache_.find(p0);
        if (it == cache_.end()) {
            State s = build_parent(p0);
            it = cache_.emplace(p0, std::move(s)).first;
        }
        return it->second;
    }

private:
    std::map<uint32_t, State> cache_;
};

static State build_reference(const State& parent, const ForkPlan& plan, uint32_t kept,
                             Winner winner, uint32_t terminal_emit, uint32_t eos_id) {
    State st = parent.clone();
    if (kept == 0) return st;
    CommittedPath path;
    const bool ok = build_committed_path(plan, kept, winner, terminal_emit, eos_id, path);
    if (!ok) throw std::runtime_error("invalid reference path");
    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t pos = plan.p0 + r;
        const uint32_t prev = pos > 0 ? st.pos_tokens[pos - 1] : 0u;
        write_position_state(st, pos, path.toks[r], path.branches[r], prev, pos > 0);
        st.pos_tokens.push_back(path.toks[r]);
        eng_hist_step(st.eng_hist, eng_comp_id(path.toks[r]));
        st.emitted_tokens.push_back(path.emits[r]);
        ++st.processed;
        ++st.emitted;
        if (eos_id != 0 && path.emits[r] == eos_id) st.finished = true;
    }
    st.anchor = path.emits.back();
    return st;
}

// ---- whole-page copy rival ------------------------------------------------
static ForkOutcome run_cow_page_rival(const State& parent, const ForkPlan& plan,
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
    if (2ull * span_pages * kKvPageBytes > kForkRecordJournalMax) {
        out.status = ForkStatus::ScratchOverflow;
        return out;
    }
    for (uint32_t i = 0; i < span_pages; ++i) {
        const uint32_t logical = first_logical + i;
        (void)st.pages[logical];
        ctr.page_snap_r += 4;
    }

    // Whole-page private copies for both children in the reclaimed region.
    for (uint32_t name = 0; name < 2; ++name) {
        for (uint32_t idx = 0; idx < span_pages; ++idx) {
            const uint32_t logical = first_logical + idx;
            const size_t off = kForkRecordJournalOff +
                               (size_t(name) * span_pages + idx) * kKvPageBytes;
            if (off + kKvPageBytes > kForkRecordJournalOff + kForkRecordJournalMax) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            uint8_t* dst = ws.spec_snap.data() + off;
            const uint32_t phys = st.pages[logical];
            if (phys != kInvalidPage && phys < PagePool::kCapacity &&
                st.pool.payload[phys].size() == kKvPageBytes) {
                std::memcpy(dst, st.pool.payload[phys].data(), kKvPageBytes);
            } else {
                std::memset(dst, 0, kKvPageBytes);
            }
            ++ctr.page_cow_copies;
            ctr.page_cow_copy_r += kKvPageBytes;
            ctr.page_cow_copy_w += kKvPageBytes;
        }
    }

    // Evaluate both children's suffix records in their private page copies.
    for (uint32_t j = 0; j < plan.S; ++j) {
        const uint32_t pos = p0 + plan.T + j;
        const uint32_t logical = pos / kPageTokens;
        const uint32_t idx = logical - first_logical;
        for (uint32_t name = 0; name < 2; ++name) {
            const size_t off = kForkRecordJournalOff +
                               (size_t(name) * span_pages + idx) * kKvPageBytes;
            if (off + kKvPageBytes > kForkRecordJournalOff + kForkRecordJournalMax) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            uint8_t* page = ws.spec_snap.data() + off;
            const uint32_t branch = 1u + name;
            const uint32_t tok = plan.suffix[name][j];
            const uint32_t full_i = 192u + pos % kPageTokens;
            const Record full = page_record_bytes(3, pos, 0, tok, branch);
            std::memcpy(page + page_latent_off(full_i), full.latent.data(), kLatentBytes);
            std::memcpy(page + page_key_off(full_i), full.key.data(), kKeyBytes);
            ctr.page_rec_eval_w += kKvRecordBytes;
            if (pos & 1u) {
                const uint32_t prev = j == 0 ? plan.trunk_tokens.back()
                                              : plan.suffix[name][j - 1];
                for (uint32_t s = 0; s < 3; ++s) {
                    const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                    const Record rec = page_record_bytes(s, pos, prev, tok, branch);
                    std::memcpy(page + page_latent_off(i), rec.latent.data(), kLatentBytes);
                    std::memcpy(page + page_key_off(i), rec.key.data(), kKeyBytes);
                    ctr.page_rec_eval_w += kKvRecordBytes;
                }
            }
        }
    }

    if (!evaluate_suffix_ring(st, plan, ws, ctr)) {
        out.status = ForkStatus::JournalOverflow;
        return out;
    }
    if (!evaluate_private_comp(plan, ws, ctr)) {
        out.status = ForkStatus::ScratchOverflow;
        return out;
    }
    const auto prefix_keys = prefix_record_keys(parent);
    for (uint32_t l = 0; l < first_logical; ++l) {
        diag.eval_prefix_pages_ok &= st.pages[l] == parent.pages[l];
        diag.eval_prefix_table_ok &= st.page_table_dev[l] == parent.page_table_dev[l];
    }
    diag.eval_prefix_comp_ok = st.comp_state == parent.comp_state;
    diag.eval_prefix_tokens_ok =
        st.pos_tokens == parent.pos_tokens && st.emitted_tokens == parent.emitted_tokens &&
        st.processed == parent.processed && st.emitted == parent.emitted;
    diag.eval_prefix_records_ok = prefix_records_unchanged(parent, st, prefix_keys);

    if (!promote_ring(st, plan, ws, path, ctr, opts.control_offset_no_common)) {
        out.status = ForkStatus::JournalOverflow;
        return out;
    }

    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t logical = (p0 + r) / kPageTokens;
        if (!ensure_page(st, logical, ctr)) {
            out.status = ForkStatus::PagePoolExhausted;
            return out;
        }
    }
    const uint32_t winner_idx = winner == Winner::A ? 0u : 1u;
    for (uint32_t r = 0; r < kept; ++r) {
        const uint32_t pos = p0 + r;
        const uint32_t logical = pos / kPageTokens;
        const uint32_t tok = path.toks[r];
        const uint32_t br = path.branches[r];
        if (r < plan.T) {
            const uint32_t full_i = 192u + pos % kPageTokens;
            if (!write_record(st, logical, full_i,
                              page_record_bytes(3, pos, 0, tok, br))) {
                out.status = ForkStatus::InvalidPlan;
                return out;
            }
            ctr.page_rec_promote_w += kKvRecordBytes;
            if (pos & 1u) {
                const uint32_t prev =
                    r > 0 ? path.toks[r - 1] : (pos > 0 ? parent.pos_tokens[pos - 1] : 0u);
                for (uint32_t s = 0; s < 3; ++s) {
                    const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                    if (!write_record(st, logical, i,
                                      page_record_bytes(s, pos, prev, tok, br))) {
                        out.status = ForkStatus::InvalidPlan;
                        return out;
                    }
                    ctr.page_rec_promote_w += kKvRecordBytes;
                }
            }
        } else {
            const uint32_t idx = logical - first_logical;
            const size_t sbase = kForkRecordJournalOff +
                                 (size_t(winner_idx) * span_pages + idx) * kKvPageBytes;
            if (sbase + kKvPageBytes > kForkRecordJournalOff + kForkRecordJournalMax) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            const uint8_t* page = ws.spec_snap.data() + sbase;
            auto copy_from_scratch = [&](uint32_t index) -> bool {
                if (index >= kPageRows) return false;
                Record rec;
                std::memcpy(rec.latent.data(), page + page_latent_off(index), kLatentBytes);
                std::memcpy(rec.key.data(), page + page_key_off(index), kKeyBytes);
                if (!write_record(st, logical, index, rec)) return false;
                ctr.page_rec_cow_read_r += kKvRecordBytes;
                ctr.page_rec_promote_w += kKvRecordBytes;
                return true;
            };
            if (!copy_from_scratch(192u + pos % kPageTokens)) {
                out.status = ForkStatus::InvalidPlan;
                return out;
            }
            if (pos & 1u) {
                for (uint32_t s = 0; s < 3; ++s)
                    if (!copy_from_scratch(64u * s + ((pos / 2u) % 64u))) {
                        out.status = ForkStatus::InvalidPlan;
                        return out;
                    }
            }
        }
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

// ---- unsafe V row-order / abs-position-corrected controls ----------------
static ForkOutcome run_v_baseline(const State& parent, const ForkPlan& plan,
                                  uint32_t kept, Winner winner,
                                  uint32_t terminal_emit, uint32_t eos_id,
                                  ForkWorkspace& ws, bool pos_mode_abs,
                                  bool override_valid = false,
                                  uint32_t override_valid_rows = 0) {
    ForkOutcome out;
    out.diag.rows = plan.row_count;
    out.diag.kept = kept;
    out.diag.pos_mode_abs = pos_mode_abs;
    out.diag.shape_status = check_shape(plan.p0, plan.C, plan.S);
    if (out.diag.shape_status != ShapeStatus::Ok) {
        out.status = ForkStatus::ShapeRejected;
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

    const uint32_t p0 = plan.p0;
    const uint32_t R = plan.row_count;
    const uint32_t start_logical = p0 / kPageTokens;
    const uint32_t last_logical = (p0 + R - 1u) / kPageTokens;
    const bool oob = last_logical >= uint32_t(kPageTableStride);
    diag.oob_page_span = oob;
    std::vector<uint32_t> orig;
    orig.reserve(last_logical - start_logical + 1);
    for (uint32_t l = start_logical; l <= last_logical; ++l) {
        orig.push_back(l < uint32_t(kPageTableStride) ? parent.pages[l] : kInvalidPage);
        ctr.page_snap_r += 4;
    }

    const size_t snap_off = comp_snap_off(kForkPlanSlot);
    std::memcpy(ws.spec_snap.data() + snap_off, parent.comp_state.data(),
                kSpecSnapCompBytes);
    ctr.comp_snap_pre_w += kSpecSnapCompBytes;
    ++ctr.d2d_copies;
    ctr.d2d_copy_bytes += kSpecSnapCompBytes;

    for (uint32_t l = start_logical; l <= last_logical; ++l) {
        if (l >= uint32_t(kPageTableStride)) continue;
        if (!ensure_page(st, l, ctr)) {
            out.status = ForkStatus::PagePoolExhausted;
            return out;
        }
    }

    for (uint32_t r = 0; r < R; ++r) {
        const RowInfo& row = plan.rows[r];
        const uint32_t pos_write = pos_mode_abs ? row.abs_pos : (p0 + r);
        const uint32_t slot = pos_write % kWindow;
        for (uint32_t layer = 0; layer < kLayers; ++layer) {
            const size_t jo = journal_off(layer, r);
            if (jo + kWindowBytes > kJournalBytes) {
                out.status = ForkStatus::JournalOverflow;
                return out;
            }
            if (pos_write < kWindow) {
                std::memset(ws.spec_snap.data() + jo, 0, kWindowBytes);
                ctr.journal_save_w += kWindowBytes;
            } else {
                std::memcpy(ws.spec_snap.data() + jo,
                            st.ring.data() + ring_local_off(layer, slot), kWindowBytes);
                ctr.journal_save_r += kWindowBytes;
                ctr.journal_save_w += kWindowBytes;
            }
            const auto rb = row_bytes(row.abs_pos, row.token, row.branch, layer);
            std::memcpy(st.ring.data() + ring_local_off(layer, slot), rb.data(),
                        kWindowBytes);
            ctr.ring_eval_w += kWindowBytes;
        }
        for (uint32_t c = 0; c < 3; ++c) {
            const size_t ok = spec_comp_save_kv_off(c) + size_t(r) * 2048;
            const size_t og = spec_comp_save_gate_off(c) + size_t(r) * 2048;
            if (og + 2048 > kSpecSnapBytes || ok + 2048 > kSpecSnapBytes) {
                out.status = ForkStatus::ScratchOverflow;
                return out;
            }
            const auto kv = comp_kv_bytes(row.abs_pos, row.token, row.branch, c, 0);
            const auto gate = comp_kv_bytes(row.abs_pos, row.token, row.branch, c, 1);
            std::memcpy(ws.spec_snap.data() + ok, kv.data(), 2048);
            std::memcpy(ws.spec_snap.data() + og, gate.data(), 2048);
            ctr.comp_save_w += 4096;
        }
        const uint32_t pos = row.abs_pos;
        const uint32_t logical = pos / kPageTokens;
        if (logical < uint32_t(kPageTableStride) && st.pages[logical] != kInvalidPage) {
            const uint32_t full_i = 192u + pos % kPageTokens;
            if (!write_record(st, logical, full_i,
                              page_record_bytes(3, pos, 0, row.token, row.branch))) {
                out.status = ForkStatus::InvalidPlan;
                return out;
            }
            ctr.page_rec_eval_w += kKvRecordBytes;
            if (pos & 1u) {
                for (uint32_t s = 0; s < 3; ++s) {
                    const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                    if (!write_record(st, logical, i,
                                      page_record_bytes(s, pos, row.prev_token, row.token,
                                                        row.branch))) {
                        out.status = ForkStatus::InvalidPlan;
                        return out;
                    }
                    ctr.page_rec_eval_w += kKvRecordBytes;
                }
            }
        }
    }

    uint32_t valid_rows = override_valid ? override_valid_rows : kept;
    if (valid_rows > R) valid_rows = R;
    diag.valid_rows = valid_rows;

    const uint32_t restore_rows = journal_restore_count(R - valid_rows);
    diag.rows_restored = restore_rows;
    if (restore_rows > 0) {
        ++ctr.ring_restore_launches;
        for (uint32_t j = 0; j < restore_rows; ++j) {
            const uint32_t rr = valid_rows + j;
            const uint32_t dest_pos =
                !pos_mode_abs ? (p0 + rr) : (rr < R ? plan.rows[rr].abs_pos : p0 + rr);
            const uint32_t slot = dest_pos % kWindow;
            for (uint32_t layer = 0; layer < kLayers; ++layer) {
                const size_t jo = journal_off(layer, rr);
                std::memcpy(st.ring.data() + ring_local_off(layer, slot),
                            ws.spec_snap.data() + jo, kWindowBytes);
                ctr.journal_restore_r += kWindowBytes;
                ctr.ring_restore_w += kWindowBytes;
            }
        }
    }

    if (valid_rows < R) {
        std::memcpy(st.comp_state.data(), ws.spec_snap.data() + snap_off,
                    kSpecSnapCompBytes);
        ctr.comp_snap_post_w += kSpecSnapCompBytes;
        ++ctr.d2d_copies;
        ctr.d2d_copy_bytes += kSpecSnapCompBytes;
        if (valid_rows > 0) {
            for (uint32_t c = 0; c < 3; ++c) {
                ++ctr.comp_replay_launches;
                const uint32_t base = c * 8192;
                const uint32_t start = valid_rows > 2 ? valid_rows - 2 : 0;
                for (uint32_t r = start; r < valid_rows; ++r) {
                    const uint32_t parity = (p0 + r) & 1u;
                    const size_t koff = spec_comp_save_kv_off(c) + size_t(r) * 2048;
                    const size_t goff = spec_comp_save_gate_off(c) + size_t(r) * 2048;
                    std::memcpy(st.comp_state.data() + base + parity * 2048,
                                ws.spec_snap.data() + koff, 2048);
                    std::memcpy(st.comp_state.data() + base + 4096 + parity * 2048,
                                ws.spec_snap.data() + goff, 2048);
                    ctr.comp_replay_w += 4096;
                }
            }
            ctr.comp_replay_r += uint64_t(valid_rows) * 3u * 4096u;
            const uint32_t pairs = (valid_rows + (p0 & 1u)) / 2u;
            if (pairs > 0) ctr.comp_pairs_w += uint64_t(pairs) * 8192u * 3u;
        }
    }

    const uint32_t release_start =
        (p0 + valid_rows) > 0 ? ((p0 + valid_rows - 1) / kPageTokens + 1) : 0;
    bool changed = false;
    for (uint32_t p = release_start; p <= last_logical; ++p) {
        if (p >= uint32_t(kPageTableStride)) continue;
        const int64_t idx = int64_t(p) - int64_t(start_logical);
        if (idx < 0 || idx >= int64_t(orig.size())) continue;
        if (orig[size_t(idx)] != kInvalidPage || st.pages[p] == kInvalidPage) continue;
        if (!st.pool.release(st.pages[p])) {
            out.status = ForkStatus::InvalidPlan;
            return out;
        }
        st.pages[p] = kInvalidPage;
        changed = true;
        ++ctr.page_release;
    }
    if (changed) {
        for (uint32_t p = release_start; p <= last_logical; ++p) {
            if (p < uint32_t(kPageTableStride)) {
                st.page_table_dev[p] = st.pages[p];
                ++ctr.page_table_store_launches;
            }
        }
    }

    st.eng_hist = parent.eng_hist;
    const uint32_t kept_rows = std::min(valid_rows, R);
    for (uint32_t r = 0; r < kept_rows; ++r)
        eng_hist_step(st.eng_hist, eng_comp_id(plan.rows[r].token));

    st.pos_tokens = parent.pos_tokens;
    for (uint32_t r = 0; r < kept_rows; ++r) st.pos_tokens.push_back(plan.rows[r].token);
    st.emitted_tokens = parent.emitted_tokens;
    st.emitted_tokens.insert(st.emitted_tokens.end(), path.emits.begin(), path.emits.end());
    st.processed = p0 + valid_rows;
    st.emitted = parent.emitted + uint32_t(path.emits.size());
    st.anchor = path.emits.empty() ? parent.anchor : path.emits.back();
    if (eos_id != 0 && !path.emits.empty() && path.emits.back() == eos_id)
        st.finished = true;
    return out;
}

// ---- case matrix ----------------------------------------------------------
struct CaseSpec {
    std::string name;
    uint32_t p0 = 0;
    uint32_t C = 0;
    uint32_t S = 0;
    uint32_t kept = 0;
    bool eos = false;
};

struct CaseResult {
    std::string name;
    uint32_t p0 = 0;
    uint32_t C = 0;
    uint32_t S = 0;
    uint32_t kept = 0;
    uint32_t rows = 0;
    uint32_t span_pages = 0;
    Winner winner = Winner::A;
    bool new_exact = false;
    bool cow_exact = false;
    bool parent_exact = false;
    bool prefix_eval_ok = false;
    bool prefix_final_ok = false;
    bool winner_only_ok = false;
    bool vrow_exact = false;
    bool vabs_exact = false;
    Counters c_new;
    Counters c_cow;
    Counters c_vrow;
    Counters c_vabs;
    StateDiff d_new;
    StateDiff d_cow;
    StateDiff d_vrow;
    StateDiff d_vabs;
};

struct MatrixSummary {
    uint32_t states = 0;
    uint32_t new_bad = 0;
    uint32_t cow_bad = 0;
    uint32_t parent_bad = 0;
    uint32_t prefix_bad = 0;
    uint32_t winner_bad = 0;
    uint32_t vrow_mismatch = 0;
    uint32_t vabs_mismatch = 0;
    uint32_t cow_copy_bad = 0;
    uint32_t journal_bad = 0;
};

static bool winner_tokens_only(const State& st, const ForkPlan& plan, uint32_t kept,
                               Winner winner) {
    if (st.pos_tokens.size() != plan.p0 + kept) return false;
    for (uint32_t r = 0; r < kept; ++r) {
        if (st.pos_tokens[plan.p0 + r] != committed_token(plan, r, winner)) return false;
    }
    if (kept > plan.T) {
        const uint32_t wi = winner == Winner::B ? 1u : 0u;
        const uint32_t n = kept - plan.T;
        for (uint32_t j = 0; j < n; ++j)
            if (st.pos_tokens[plan.p0 + plan.T + j] != plan.suffix[wi][j]) return false;
    }
    return true;
}

static void run_case(ParentCache& parents, const CaseSpec& cs, uint32_t tag_no,
                     ForkWorkspace& ws, MatrixSummary* sum,
                     std::vector<CaseResult>* records = nullptr,
                     bool print_failures = true) {
    const State& parent_base = parents.get(cs.p0);
    for (int wi = 0; wi < 2; ++wi) {
        const Winner winner = wi == 0 ? Winner::A : Winner::B;
        const State& parent = parent_base;
        const uint32_t tag = tag_no * 7u + uint32_t(wi) * 3u + 1u;
        ForkPlan plan;
        if (!make_fork_plan(parent, cs.p0, cs.C, cs.S, tag, plan)) {
            if (print_failures) emit("  FAIL plan construction " + cs.name);
            if (sum) {
                ++sum->states;
                ++sum->new_bad;
            }
            continue;
        }
        const uint32_t terminal_emit =
            (cs.eos ? 9500u : 8500u) + tag_no * 10u + uint32_t(wi);
        const uint32_t eos_id = cs.eos ? terminal_emit : 0u;
        const State ref = build_reference(parent, plan, cs.kept, winner, terminal_emit, eos_id);

        const ForkOutcome nw = run_fork_transaction(
            parent, plan, cs.kept, winner, terminal_emit, eos_id, ws);
        const ForkOutcome cow = run_cow_page_rival(
            parent, plan, cs.kept, winner, terminal_emit, eos_id, ws);
        const ForkOutcome vr = run_v_baseline(
            parent, plan, cs.kept, winner, terminal_emit, eos_id, ws, false);
        const ForkOutcome va = run_v_baseline(
            parent, plan, cs.kept, winner, terminal_emit, eos_id, ws, true);

        const StateDiff dn = diff_states(nw.state, ref);
        const StateDiff dc = diff_states(cow.state, ref);
        const StateDiff dvr = diff_states(vr.state, ref);
        const StateDiff dva = diff_states(va.state, ref);
        const StateDiff dp = cs.kept == 0 ? diff_states(nw.state, parent) : StateDiff{};

        const uint32_t span_pages = (cs.p0 + cs.C + cs.S) / kPageTokens -
                                    cs.p0 / kPageTokens + 1u;
        const bool prefix_eval = nw.diag.eval_prefix_pages_ok &&
                                 nw.diag.eval_prefix_table_ok &&
                                 nw.diag.eval_prefix_comp_ok &&
                                 nw.diag.eval_prefix_tokens_ok &&
                                 nw.diag.eval_prefix_records_ok && cow.diag.eval_prefix_pages_ok &&
                                 cow.diag.eval_prefix_table_ok && cow.diag.eval_prefix_comp_ok &&
                                 cow.diag.eval_prefix_tokens_ok &&
                                 cow.diag.eval_prefix_records_ok;
        const bool prefix_final = nw.diag.prefix_ok && cow.diag.prefix_ok;
        const bool winner_ok = winner_tokens_only(nw.state, plan, cs.kept, winner) &&
                               winner_tokens_only(cow.state, plan, cs.kept, winner);

        if (sum) {
            ++sum->states;
            if (!dn.empty()) ++sum->new_bad;
            if (!dc.empty()) ++sum->cow_bad;
            if (!dp.empty()) ++sum->parent_bad;
            if (!prefix_eval || !prefix_final) ++sum->prefix_bad;
            if (!winner_ok) ++sum->winner_bad;
            if (!dvr.empty()) ++sum->vrow_mismatch;
            if (!dva.empty()) ++sum->vabs_mismatch;
            if (cow.counters.page_cow_copies != 2u * span_pages) ++sum->cow_copy_bad;
            if (nw.diag.journal_entries != plan.S ||
                nw.counters.journal_save_w != uint64_t(plan.S) * kLayers * kWindowBytes)
                ++sum->journal_bad;
        }
        if (print_failures && (!dn.empty() || !dc.empty() || !dp.empty() ||
                               !prefix_eval || !prefix_final || !winner_ok)) {
            std::cout << "    MISMATCH " << cs.name << " w=" << winner_name(winner)
                      << " new=" << dn.summary() << " cow=" << dc.summary()
                      << " parent=" << dp.summary()
                      << " prefix=" << (prefix_eval && prefix_final ? "ok" : "bad")
                      << " winner=" << (winner_ok ? "ok" : "bad") << "\n";
        }
        if (print_failures && dvr.empty())
            std::cout << "    VROW_MATCH " << cs.name << " p0=" << cs.p0
                      << " C=" << cs.C << " S=" << cs.S << " kept=" << cs.kept
                      << " w=" << winner_name(winner) << "\n";
        if (records) {
            CaseResult rec;
            rec.name = cs.name;
            rec.p0 = cs.p0;
            rec.C = cs.C;
            rec.S = cs.S;
            rec.kept = cs.kept;
            rec.rows = plan.row_count;
            rec.span_pages = span_pages;
            rec.winner = winner;
            rec.new_exact = dn.empty();
            rec.cow_exact = dc.empty();
            rec.parent_exact = dp.empty();
            rec.prefix_eval_ok = prefix_eval;
            rec.prefix_final_ok = prefix_final;
            rec.winner_only_ok = winner_ok;
            rec.vrow_exact = dvr.empty();
            rec.vabs_exact = dva.empty();
            rec.c_new = nw.counters;
            rec.c_cow = cow.counters;
            rec.c_vrow = vr.counters;
            rec.c_vabs = va.counters;
            rec.d_new = dn;
            rec.d_cow = dc;
            rec.d_vrow = dvr;
            rec.d_vabs = dva;
            records->push_back(rec);
        }
    }
}

// ---- helper witnesses -----------------------------------------------------
static const uint8_t* ring_slot_ptr(const State& st, uint32_t layer, uint32_t slot) {
    return st.ring.data() + ring_local_off(layer, slot);
}

static const uint8_t* payload_record_ptr(const State& st, uint32_t logical) {
    const uint32_t phys = st.pages[logical];
    if (phys >= PagePool::kCapacity || st.pool.payload[phys].size() != kKvPageBytes)
        return nullptr;
    return st.pool.payload[phys].data();
}

static bool record_equal(const uint8_t* page, uint32_t index, const Record& rec) {
    if (!page || index >= kPageRows) return false;
    return std::memcmp(page + page_latent_off(index), rec.latent.data(), kLatentBytes) == 0 &&
           std::memcmp(page + page_key_off(index), rec.key.data(), kKeyBytes) == 0;
}

static bool record_zero(const uint8_t* page, uint32_t index) {
    if (!page || index >= kPageRows) return false;
    for (uint32_t i = 0; i < kLatentBytes; ++i)
        if (page[page_latent_off(index) + i] != 0) return false;
    for (uint32_t i = 0; i < kKeyBytes; ++i)
        if (page[page_key_off(index) + i] != 0) return false;
    return true;
}

static bool record_same_bytes(const uint8_t* a, uint32_t ai, const uint8_t* b,
                              uint32_t bi) {
    if (!a || !b || ai >= kPageRows || bi >= kPageRows) return false;
    return std::memcmp(a + page_latent_off(ai), b + page_latent_off(bi),
                       kLatentBytes) == 0 &&
           std::memcmp(a + page_key_off(ai), b + page_key_off(bi), kKeyBytes) == 0;
}

// ---- sections -------------------------------------------------------------
static void section_a() {
    emit("== A. V constants, offsets and compression-state equivalence ==");
    check("A0 V geometry constants",
          (kLayers == 40 && kWindow == 128 && kWindowBytes == 528 &&
           kSpecBatchRows == 576 && kSpecMaxDrafts == 512 && kSpecMaxRows == 513 &&
           kSpecSlots == 256 && kKVDim == 512 && kSpecCompMaxRows == 576 &&
           kHybridMaxRows == 16),
          "layers=40 window=128 bytes=528 rows=576 drafts=512 maxrows=513 "
          "slots=256 kvdim=512 comprows=576 hybrid=16");
    check("A1 ring size kSpecSnapWinBytes", kSpecSnapWinBytes == 2703360,
          "40*128*528=" + fmt_u64(kSpecSnapWinBytes));
    check("A2 journal bytes kJournalBytes", kJournalBytes == 12165120,
          "40*576*528=" + fmt_u64(kJournalBytes));
    check("A3 comp snapshot bytes", kSpecSnapCompBytes == 24576,
          "3*4*512*4=" + fmt_u64(kSpecSnapCompBytes));
    check("A4 kSpecSnapCompSaveOff",
          kSpecSnapCompSaveOff == 18456576,
          "align256(12165120 + 256*24576)=" + fmt_u64(kSpecSnapCompSaveOff));
    check("A5 kSpecSnapBytes",
          kSpecSnapBytes == 25534464 &&
              kSpecSnapBytes <= size_t(25) * 1024 * 1024,
          fmt_u64(kSpecSnapBytes) + " <= 26214400");
    check("A6 page layout asserts",
          kPageRows * kLatentBytes == kPageKeyOffset &&
              kPageKeyOffset + kPageRows * kKeyBytes == kKvPageBytes &&
              kKvRecordBytes == 356,
          "320*288=92160; 92160+320*68=113920; record=356");
    check("A7 ring global offset slot 3",
          ring_global_off(kSeqSlot, 2, 130) ==
              kSeqSlot * kSpecSnapWinBytes + ring_local_off(2, 130),
          "offset=" + fmt_u64(ring_global_off(kSeqSlot, 2, 130)));
    check("A8 journal offset layer 39 row 575 ends at kJournalBytes",
          journal_off(39, 575) + kWindowBytes == kJournalBytes,
          "end=" + fmt_u64(journal_off(39, 575) + kWindowBytes));
    check("A9 comp snapshot offset slot_index 5",
          comp_snap_off(kForkPlanSlot) + kSpecSnapCompBytes <= kSpecSnapCompSaveOff,
          "offset=" + fmt_u64(comp_snap_off(kForkPlanSlot)) + " end=" +
              fmt_u64(comp_snap_off(kForkPlanSlot) + kSpecSnapCompBytes));
    const size_t gate2_end = spec_comp_save_gate_off(2) + kSpecCompMaxRows * kKVDim * 4;
    check("A10 spec_comp_save gate(2) ends at kSpecSnapBytes",
          gate2_end == kSpecSnapBytes, "end=" + fmt_u64(gate2_end));
    check("A11 fork scratch fits reclaimed comp-save region and COW pages",
          kForkRecordJournalOff == kSpecSnapCompSaveOff &&
              kForkChildStateOff + 2 * kForkChildStateBytes <= kSpecSnapBytes &&
              2 * 2 * kKvPageBytes <= kForkRecordJournalMax,
          "rec_off=" + fmt_u64(kForkRecordJournalOff) + " child_off=" +
              fmt_u64(kForkChildStateOff) + " rec_cap=" +
              fmt_u64(kForkRecordJournalMax));

    // Literal k_compress_step update vs last-row-per-parity fast slices.
    bool comp_ok = true;
    for (uint32_t rows_n = 0; rows_n <= 8; ++rows_n) {
        for (uint32_t start : {0u, 1u, 125u, 127u}) {
            std::vector<std::array<uint8_t, 6144>> kv_rows(rows_n), gate_rows(rows_n);
            for (uint32_t r = 0; r < rows_n; ++r) {
                for (uint32_t c = 0; c < 3; ++c) {
                    const auto kv = comp_kv_bytes(start + r, r, 0, c, 0);
                    const auto gate = comp_kv_bytes(start + r, r, 0, c, 1);
                    std::memcpy(kv_rows[r].data() + c * 2048, kv.data(), 2048);
                    std::memcpy(gate_rows[r].data() + c * 2048, gate.data(), 2048);
                }
            }
            std::vector<uint8_t> literal(kSpecSnapCompBytes, 0);
            if (rows_n > 0) {
                const uint32_t first = rows_n > 1 ? rows_n - 2 : 0;
                for (uint32_t r = first; r < rows_n; ++r) {
                    const uint32_t parity = (start + r) & 1u;
                    for (uint32_t c = 0; c < 3; ++c) {
                        const size_t base = size_t(c) * 8192 + size_t(parity) * 2048;
                        std::memcpy(literal.data() + base, kv_rows[r].data() + c * 2048, 2048);
                        std::memcpy(literal.data() + base + 4096,
                                    gate_rows[r].data() + c * 2048, 2048);
                    }
                }
            }
            std::vector<uint32_t> toks;
            std::vector<uint32_t> brs;
            for (uint32_t r = 0; r < rows_n; ++r) {
                toks.push_back(r);
                brs.push_back(0);
            }
            std::vector<uint8_t> fast(kSpecSnapCompBytes, 0);
            for (const auto& s : state_slices_from_rows(start, toks, brs))
                store_comp_slice(fast, s.c, s.parity, s.kv, s.gate);
            if (literal != fast) comp_ok = false;
        }
    }
    check("A12 state update == last row of each parity (rows 0..8 starts 0/1/125/127)",
          comp_ok, "literal k_compress_step vs state_slices_from_rows");
    check("A13 V restore clamp and valid_rows floor",
          journal_restore_count(500) == 128 && journal_restore_count(7) == 7 &&
              spec_valid_rows(8, 0) == 1,
          "clamp=128; spec_valid_rows(8,0)=1");
}

static void section_b(ParentCache& parents, ForkWorkspace& ws) {
    emit("");
    emit("== B. V shape caps: 1+2*1/2/3, legal hybrid rows <=16, unsupported larger ==");
    // B1: legal shape sweep and cap statuses.
    uint32_t legal = 0;
    uint32_t legal_bad = 0;
    for (uint32_t S = 1; S <= 7; ++S) {
        for (uint32_t C = 0; C <= 13; ++C) {
            const uint32_t rows = 1u + C + 2u * S;
            if (rows > kHybridMaxRows) continue;
            ++legal;
            uint32_t seen = 0;
            const ShapeStatus st = check_shape(200, C, S, &seen);
            if (st != ShapeStatus::Ok || seen != rows) ++legal_bad;
        }
    }
    check("B1a every legal hybrid shape (S>=1, 1+C+2S<=16) accepted",
          legal == 56 && legal_bad == 0,
          "legal_shapes=" + fmt_u64(legal) + " expected=56 bad=" + fmt_u64(legal_bad));

    uint32_t r3 = 0, r5 = 0, r7 = 0;
    const bool cap_small =
        check_shape(200, 0, 1, &r3) == ShapeStatus::Ok && r3 == 3 &&
        check_shape(200, 0, 2, &r5) == ShapeStatus::Ok && r5 == 5 &&
        check_shape(200, 0, 3, &r7) == ShapeStatus::Ok && r7 == 7;
    check("B1b first cap shapes 1+2*1/2/3 -> R=3/5/7 accepted", cap_small,
          "R=3,5,7");

    const State& p200 = parents.get(200);
    const ShapeStatus st17 = check_shape(200, 0, 8);
    const ShapeStatus st127 = check_shape(200, 0, 127);
    const ShapeStatus st287 = check_shape(200, 0, 287);
    const ShapeStatus st_batch = check_shape(200, 0, 288);
    const ShapeStatus st_span = check_shape(1048562, 13, 1);
    ForkPlan bad_plan;
    const bool plan_17 = make_fork_plan(p200, 200, 0, 8, 1, bad_plan);
    const bool plan_127 = make_fork_plan(p200, 200, 0, 127, 1, bad_plan);
    const bool plan_287 = make_fork_plan(p200, 200, 0, 287, 1, bad_plan);
    check("B1c larger D197 cases are unsupported with distinct cap reasons",
          st17 == ShapeStatus::ExceedsHybridCap &&
              st127 == ShapeStatus::ExceedsHybridCap &&
              st287 == ShapeStatus::ExceedsSingleSeqCap &&
              st_batch == ShapeStatus::ExceedsBatchCap &&
              st_span == ShapeStatus::SpanOutOfRange && !plan_17 && !plan_127 &&
              !plan_287,
          "S=8:" + std::string(shape_status_name(st17)) +
              " S=127:" + shape_status_name(st127) +
              " S=287:" + shape_status_name(st287) +
              " S=288:" + shape_status_name(st_batch));

    // B2: exercise the 1+2*S shapes first with full miss/partial/bonus/EOS/cancel.
    MatrixSummary cap_sum;
    uint32_t tag_no = 1;
    std::vector<CaseSpec> cap_cases;
    for (uint32_t S = 1; S <= 3; ++S) {
        const uint32_t T = 1;
        cap_cases.push_back({"cap_miss", 200, 0, S, T, false});
        if (S >= 2) cap_cases.push_back({"cap_partial", 200, 0, S, T + 1, false});
        if (S >= 3) cap_cases.push_back({"cap_last_reject", 200, 0, S, T + S - 1, false});
        cap_cases.push_back({"cap_bonus", 200, 0, S, T + S, false});
        cap_cases.push_back({"cap_eos_trunk", 200, 0, S, T, true});
        cap_cases.push_back({"cap_eos_suffix", 200, 0, S, T + 1, true});
        cap_cases.push_back({"cap_cancel", 200, 0, S, 0, false});
    }
    for (const auto& cs : cap_cases) run_case(parents, cs, tag_no++, ws, &cap_sum);
    check("B2a 1+2*1/2/3 matrix new path exact (full miss/partial/bonus/EOS/cancel)",
          cap_sum.new_bad == 0 && cap_sum.parent_bad == 0 && cap_sum.prefix_bad == 0 &&
              cap_sum.winner_bad == 0 && cap_sum.journal_bad == 0,
          "states=" + fmt_u64(cap_sum.states) + " new_bad=" +
              fmt_u64(cap_sum.new_bad) + " prefix_bad=" + fmt_u64(cap_sum.prefix_bad));
    check("B2b whole-page copy rival exact on 1+2*1/2/3 matrix",
          cap_sum.cow_bad == 0 && cap_sum.cow_copy_bad == 0,
          "states=" + fmt_u64(cap_sum.states) + " cow_bad=" +
              fmt_u64(cap_sum.cow_bad) + " copy_count_bad=" +
              fmt_u64(cap_sum.cow_copy_bad));
    check("B2c unsafe row-order / abs-pos V controls mismatch on cap matrix",
          cap_sum.vrow_mismatch > 0 && cap_sum.vabs_mismatch > 0,
          "Vrow=" + fmt_u64(cap_sum.vrow_mismatch) + "/" +
              fmt_u64(cap_sum.states) + " Vabs=" + fmt_u64(cap_sum.vabs_mismatch) +
              "/" + fmt_u64(cap_sum.states));

    // B3: legal hybrid rows <=16 exactness sweep (winner A full accept) + R=16 boundaries.
    MatrixSummary legal_sum;
    for (uint32_t S = 1; S <= 7; ++S) {
        for (uint32_t C = 0; C <= 13; ++C) {
            const uint32_t T = C + 1;
            const uint32_t R = 1u + C + 2u * S;
            if (R > kHybridMaxRows) continue;
            const CaseSpec cs{"legal_full_accept", 200, C, S, T + S, false};
            // Run both winners for the full legal sweep; each shape is exercised.
            run_case(parents, cs, tag_no++, ws, &legal_sum);
        }
    }
    const uint32_t expected_legal_states = 56u * 2u;
    check("B3a all legal hybrid shapes <=16 full accept exact (both winners)",
          legal_sum.states == expected_legal_states && legal_sum.new_bad == 0 &&
              legal_sum.cow_bad == 0 && legal_sum.prefix_bad == 0 &&
              legal_sum.winner_bad == 0 && legal_sum.journal_bad == 0 &&
              legal_sum.cow_copy_bad == 0,
          "states=" + fmt_u64(legal_sum.states) + " expected=" +
              fmt_u64(expected_legal_states) + " new_bad=" +
              fmt_u64(legal_sum.new_bad) + " cow_bad=" + fmt_u64(legal_sum.cow_bad));
    check("B3b unsafe V controls mismatch on legal hybrid sweep",
          legal_sum.vrow_mismatch > 0 && legal_sum.vabs_mismatch > 0,
          "Vrow=" + fmt_u64(legal_sum.vrow_mismatch) + "/" +
              fmt_u64(legal_sum.states) + " Vabs=" + fmt_u64(legal_sum.vabs_mismatch) +
              "/" + fmt_u64(legal_sum.states));

    MatrixSummary boundary_sum;
    for (uint32_t C : {1u, 7u, 13u}) {
        const uint32_t S = (kHybridMaxRows - (C + 1)) / 2;
        const uint32_t T = C + 1;
        const uint32_t R = 1u + C + 2u * S;
        if (R != kHybridMaxRows) continue;
        for (uint32_t kept : {T, T + S}) {
            const CaseSpec cs{"hybrid16_boundary", 200, C, S, kept, false};
            run_case(parents, cs, tag_no++, ws, &boundary_sum);
        }
    }
    check("B3c legal hybrid boundary R=16 shapes (trunk-heavy/balanced/suffix-heavy)",
          boundary_sum.states == 12 && boundary_sum.new_bad == 0 &&
              boundary_sum.cow_bad == 0 && boundary_sum.prefix_bad == 0 &&
              boundary_sum.vrow_mismatch > 0 && boundary_sum.vabs_mismatch > 0,
          "states=" + fmt_u64(boundary_sum.states) + " new_bad=" +
              fmt_u64(boundary_sum.new_bad) + " cow_bad=" +
              fmt_u64(boundary_sum.cow_bad) + " Vrow=" +
              fmt_u64(boundary_sum.vrow_mismatch) + " Vabs=" +
              fmt_u64(boundary_sum.vabs_mismatch));
}

static std::vector<CaseResult> section_c(ParentCache& parents, ForkWorkspace& ws) {
    emit("");
    emit("== C. page seams 126/127/128, ring wraps, outcomes ==");
    MatrixSummary all_sum;
    std::vector<CaseResult> records;
    uint32_t tag_no = 100;
    std::vector<CaseSpec> base_cases = {
        {"first_reject", 200, 1, 4, 2, false},
        {"last_reject", 200, 1, 4, 5, false},
        {"full_accept", 200, 1, 4, 6, false},
        {"eos_trunk", 200, 1, 4, 2, true},
        {"eos_first_suffix", 200, 1, 4, 3, true},
        {"trunk_mid_reject", 200, 1, 4, 1, false},
        {"cancellation", 200, 1, 4, 0, false},
        {"all_lost", 200, 1, 4, 0, false},
    };
    for (const auto& cs : base_cases)
        run_case(parents, cs, tag_no++, ws, &all_sum, &records);

    MatrixSummary seam_sum;
    uint32_t seam_tag = 200;
    for (uint32_t p0 : {126u, 127u, 128u}) {
        std::vector<CaseSpec> seam_cases = {
            {"seam_full_miss", p0, 1, 4, 2, false},
            {"seam_partial", p0, 1, 4, 3, false},
            {"seam_last_reject", p0, 1, 4, 5, false},
            {"seam_bonus", p0, 1, 4, 6, false},
            {"seam_eos_suffix", p0, 1, 4, 3, true},
            {"seam_cancel", p0, 1, 4, 0, false},
        };
        for (const auto& cs : seam_cases)
            run_case(parents, cs, seam_tag++, ws, &seam_sum, &records);
    }
    // A long-suffix wrap crossing 128 with R=15 (legal hybrid).
    for (uint32_t p0 : {120u, 126u}) {
        const CaseSpec cs{"long_wrap_R15", p0, 0, 7, 8, false};
        run_case(parents, cs, seam_tag++, ws, &seam_sum, &records);
    }
    const uint32_t seam_expected = (3u * 6u + 2u) * 2u;
    check("C1 page seams 126/127/128 and ring wraps exact for new path",
          seam_sum.states == seam_expected && seam_sum.new_bad == 0 &&
              seam_sum.parent_bad == 0 && seam_sum.prefix_bad == 0 &&
              seam_sum.winner_bad == 0 && seam_sum.journal_bad == 0,
          "states=" + fmt_u64(seam_sum.states) + " expected=" +
              fmt_u64(seam_expected) + " new_bad=" + fmt_u64(seam_sum.new_bad) +
              " prefix_bad=" + fmt_u64(seam_sum.prefix_bad));
    check("C2 COW rival exact on seam/wrap cases",
          seam_sum.cow_bad == 0 && seam_sum.cow_copy_bad == 0,
          "cow_bad=" + fmt_u64(seam_sum.cow_bad) + " copy_bad=" +
              fmt_u64(seam_sum.cow_copy_bad));
    check("C3 unsafe row-order / abs-pos V controls mismatch on seam/wrap cases",
          seam_sum.vrow_mismatch > 0 && seam_sum.vabs_mismatch > 0,
          "Vrow=" + fmt_u64(seam_sum.vrow_mismatch) + "/" +
              fmt_u64(seam_sum.states) + " Vabs=" + fmt_u64(seam_sum.vabs_mismatch) +
              "/" + fmt_u64(seam_sum.states));
    check("C4 base outcome matrix exact new/COW and V controls unsafe",
          all_sum.states == 16 && all_sum.new_bad == 0 && all_sum.cow_bad == 0 &&
              all_sum.parent_bad == 0 && all_sum.prefix_bad == 0 &&
              all_sum.winner_bad == 0 && all_sum.vrow_mismatch > 0 &&
              all_sum.vabs_mismatch > 0,
          "states=" + fmt_u64(all_sum.states) + " new_bad=" +
              fmt_u64(all_sum.new_bad) + " cow_bad=" + fmt_u64(all_sum.cow_bad) +
              " Vrow=" + fmt_u64(all_sum.vrow_mismatch) + " Vabs=" +
              fmt_u64(all_sum.vabs_mismatch));
    return records;
}

static void section_d(const std::vector<CaseResult>& records, ForkWorkspace& ws) {
    emit("");
    emit("== D. counted cost: new fork path vs whole-page copy rival vs V ==");
    auto find = [&](const std::string& name, Winner w) -> const CaseResult* {
        for (const auto& r : records)
            if (r.name == name && r.p0 == 200 && r.C == 1 && r.S == 4 && r.winner == w)
                return &r;
        return nullptr;
    };
    emit("  base p0=200 C=1 S=4 R=10, winner A (new path / COW rival / V row mode)");
    const std::vector<std::string> names = {
        "first_reject", "last_reject", "full_accept", "eos_trunk",
        "eos_first_suffix", "trunk_mid_reject", "cancellation", "all_lost"};
    for (const auto& name : names) {
        const CaseResult* r = find(name, Winner::A);
        if (!r) continue;
        std::ostringstream os;
        os << "  " << pad_right(name, 18) << " kept=" << std::setw(2) << r->kept
           << " | new j=" << r->c_new.journal_save_w
           << " ring=" << (r->c_new.ring_eval_w + r->c_new.ring_promote_w + r->c_new.ring_restore_w)
           << " comp=" << (r->c_new.comp_eval_w + r->c_new.comp_promote_w)
           << " pgRec=" << (r->c_new.page_rec_journal_w + r->c_new.page_rec_eval_w +
                            r->c_new.page_rec_promote_w + r->c_new.page_rec_restore_w)
           << " pages=" << r->c_new.page_alloc << "/" << r->c_new.page_release
           << " cp/l=" << r->c_new.d2d_copies << "/" << r->c_new.launches()
           << " moved=" << r->c_new.moved_bytes()
           << " | COW copies=" << r->c_cow.page_cow_copies
           << " copyB=" << r->c_cow.cow_copy_bytes()
           << " moved=" << r->c_cow.moved_bytes()
           << " | Vrow moved=" << r->c_vrow.moved_bytes()
           << " exact=" << (r->vrow_exact ? "y" : "n");
        emit(os.str());
    }
    struct Expected {
        const char* name;
        uint64_t j;
        uint64_t ring;
        uint64_t comp;
        uint64_t pg;
        uint64_t launches;
        uint64_t moved;
        uint64_t v_launches;
        uint64_t v_moved;
    };
    const Expected expected[] = {
        {"first_reject", 84480, 295680, 73728, 16020, 1, 645992, 4, 1226184},
        {"last_reject", 84480, 295680, 73728, 16020, 1, 580496, 4, 1160904},
        {"full_accept", 84480, 295680, 73728, 16020, 1, 557952, 4, 1155528},
        {"eos_trunk", 84480, 295680, 73728, 16020, 1, 645992, 4, 1226184},
        {"eos_first_suffix", 84480, 295680, 73728, 16020, 1, 624516, 4, 1196232},
        {"trunk_mid_reject", 84480, 274560, 61440, 14596, 1, 611160, 4, 1219272},
        {"cancellation", 84480, 253440, 49152, 14240, 1, 577396, 1, 1236936},
        {"all_lost", 84480, 253440, 49152, 14240, 1, 577396, 1, 1236936},
    };
    bool literal_ok = true;
    bool v_literal_ok = true;
    for (const auto& e : expected) {
        const CaseResult* r = find(e.name, Winner::A);
        if (!r) {
            literal_ok = false;
            v_literal_ok = false;
            continue;
        }
        const uint64_t ring = r->c_new.ring_eval_w + r->c_new.ring_promote_w +
                              r->c_new.ring_restore_w;
        const uint64_t comp = r->c_new.comp_eval_w + r->c_new.comp_promote_w;
        const uint64_t pg = r->c_new.page_rec_journal_w + r->c_new.page_rec_eval_w +
                            r->c_new.page_rec_promote_w + r->c_new.page_rec_restore_w;
        if (r->c_new.journal_save_w != e.j || ring != e.ring || comp != e.comp ||
            pg != e.pg || r->c_new.launches() != e.launches ||
            r->c_new.moved_bytes() != e.moved)
            literal_ok = false;
        if (r->c_vrow.launches() != e.v_launches ||
            r->c_vrow.moved_bytes() != e.v_moved)
            v_literal_ok = false;
    }
    check("D1 base-shape new-path byte/launch counts match D197 literals",
          literal_ok, "8 cases: journal/ring/comp/pageRec/launches/moved");
    check("D1b unsafe V row-control counts match D197 literals",
          v_literal_ok, "8 cases: launches/moved");

    bool cost_same = true;
    for (const auto& name : names) {
        const CaseResult* a = find(name, Winner::A);
        const CaseResult* b = find(name, Winner::B);
        if (!a || !b || a->c_new.write_bytes() != b->c_new.write_bytes() ||
            a->c_new.launches() != b->c_new.launches())
            cost_same = false;
    }
    check("D2 new-path cost independent of winner A/B on base matrix", cost_same,
          "8 cases write_bytes and launches equal");

    // Whole-page rival is a genuine whole-page copy cost and is exact; new path
    // should move fewer logical bytes on base cases.
    bool cow_cost_ok = true;
    bool cow_more_than_new = true;
    for (const auto& name : names) {
        const CaseResult* r = find(name, Winner::A);
        if (!r) continue;
        const uint64_t expect_copy = 2ull * r->span_pages * kKvPageBytes;
        if (r->c_cow.cow_copy_bytes() != expect_copy) cow_cost_ok = false;
        if (r->c_cow.moved_bytes() <= r->c_new.moved_bytes()) cow_more_than_new = false;
    }
    check("D3 COW copy count equals 2 children x span pages; exact",
          cow_cost_ok && find("full_accept", Winner::A)->cow_exact,
          "copy_bytes=2*span_pages*113920; full_accept cow_exact");
    check("D4 base-case whole-page rival moves more logical bytes than new path",
          cow_more_than_new, "all 8 base cases");

    // Legal R=16 cost summary (C=7,S=4, full accept kept=12) for new/rival/V.
    const uint32_t p0 = 200, C = 7, S = 4, T = C + 1;
    const State& parent = build_parent(200);
    ForkPlan plan;
    if (make_fork_plan(parent, p0, C, S, 300, plan)) {
        const auto ref = build_reference(parent, plan, T + S, Winner::A, 9001, 0);
        const auto nw = run_fork_transaction(parent, plan, T + S, Winner::A, 9001, 0, ws);
        const auto cow = run_cow_page_rival(parent, plan, T + S, Winner::A, 9001, 0, ws);
        const auto vr = run_v_baseline(parent, plan, T + S, Winner::A, 9001, 0, ws, false);
        const bool exact = diff_states(nw.state, ref).empty() &&
                           diff_states(cow.state, ref).empty() &&
                           !diff_states(vr.state, ref).empty();
        std::ostringstream os;
        os << "new_moved=" << nw.counters.moved_bytes()
           << " cow_copy=" << cow.counters.cow_copy_bytes()
           << " cow_moved=" << cow.counters.moved_bytes()
           << " Vrow_moved=" << vr.counters.moved_bytes()
           << " new_launches=" << nw.counters.launches()
           << " Vrow_launches=" << vr.counters.launches();
        emit("  R=16 C=7 S=4 full_accept: " + os.str());
        check("D5 legal R=16 boundary cost/exactness summary", exact,
              "new/cow exact, Vrow mismatch; " + os.str());
    } else {
        check("D5 legal R=16 boundary cost/exactness summary", false,
              "plan construction failed");
    }
}

static void section_e(ParentCache& parents, ForkWorkspace& ws) {
    emit("");
    emit("== E. modified-byte witnesses and negative controls ==");
    const State& parent = parents.get(200);
    const uint32_t p0 = 200, C = 1, S = 4, T = C + 1;
    ForkPlan plan;
    const uint32_t tag = 91;
    if (!make_fork_plan(parent, p0, C, S, tag, plan)) {
        check("E0 witness plan", false, "plan failed");
        return;
    }
    const uint32_t terminal = 8901;
    const uint32_t kept = T + S;

    // E1: V sibling overwrite witness + new first-touch pre-step witness.
    const auto vabs = run_v_baseline(parent, plan, kept, Winner::A, terminal, 0, ws, true);
    const uint32_t first_suffix_pos = p0 + T;
    const uint32_t layer = 0;
    const uint32_t slot = first_suffix_pos % kWindow;
    std::array<uint8_t, kWindowBytes> pre_row{};
    std::memcpy(pre_row.data(), ring_slot_ptr(parent, layer, slot), kWindowBytes);
    const auto a_row = row_bytes(first_suffix_pos, plan.suffix[0][0], 1, layer);
    const auto b_row = row_bytes(first_suffix_pos, plan.suffix[1][0], 2, layer);
    const uint32_t b_row_index = T + 1;
    std::array<uint8_t, kWindowBytes> v_jB{};
    std::memcpy(v_jB.data(), ws.spec_snap.data() + journal_off(layer, b_row_index),
                kWindowBytes);
    check("E1 V row-indexed journal saves sibling A into B row, not pre-step",
          v_jB == a_row && v_jB != pre_row && !diff_states(vabs.state, parent).empty(),
          "journal[row=" + fmt_u64(b_row_index) + ",layer0] == A:" +
              std::string(v_jB == a_row ? "yes" : "no") + " !=pre:" +
              (v_jB != pre_row ? "yes" : "no"));

    const auto nw = run_fork_transaction(parent, plan, kept, Winner::A, terminal, 0, ws);
    const auto ref = build_reference(parent, plan, kept, Winner::A, terminal, 0);
    const int32_t jrow = ws.ring_journal[slot];
    std::array<uint8_t, kWindowBytes> n_j{};
    if (jrow >= 0)
        std::memcpy(n_j.data(), ws.spec_snap.data() + journal_off(layer, uint32_t(jrow)),
                    kWindowBytes);
    check("E2 new first-touch journal equals pre-step, not sibling; exact",
          jrow >= 0 && n_j == pre_row && n_j != a_row && n_j != b_row &&
              diff_states(nw.state, ref).empty(),
          "slot=" + fmt_u64(slot) + " jrow=" + fmt_u64(uint64_t(std::max(jrow, 0))) +
              " pre=" + (n_j == pre_row ? "yes" : "no"));

    // E2b: exact spec_snap arithmetic offsets: all journal slices, both child
    // parity scratch blocks, and every first-touch record journal entry.
    bool journal_offsets_ok = true;
    for (uint32_t j = 0; j < S; ++j) {
        const uint32_t pos = first_suffix_pos + j;
        const uint32_t sslot = pos % kWindow;
        const int32_t map_row = ws.ring_journal[sslot];
        if (map_row != int32_t(j)) journal_offsets_ok = false;
        if (map_row < 0) continue;
        for (uint32_t lyr = 0; lyr < kLayers; ++lyr) {
            const size_t jo = journal_off(lyr, uint32_t(map_row));
            if (jo + kWindowBytes > kJournalBytes ||
                std::memcmp(ws.spec_snap.data() + jo,
                            ring_slot_ptr(parent, lyr, sslot), kWindowBytes) != 0)
                journal_offsets_ok = false;
        }
    }
    bool child_scratch_ok = true;
    for (uint32_t name = 0; name < 2; ++name) {
        std::vector<uint32_t> toks = plan.trunk_tokens;
        std::vector<uint32_t> br(plan.T, 0u);
        toks.insert(toks.end(), plan.suffix[name].begin(), plan.suffix[name].end());
        br.insert(br.end(), plan.S, 1u + name);
        const auto slices = state_slices_from_rows(p0, toks, br);
        if (slices.size() != 6) child_scratch_ok = false;
        const size_t base = kForkChildStateOff + size_t(name) * kForkChildStateBytes;
        for (const auto& s : slices) {
            const size_t off = base + size_t(s.c) * 8192 + size_t(s.parity) * 2048;
            if (off + 4096 + 2048 > base + kForkChildStateBytes ||
                std::memcmp(ws.spec_snap.data() + off, s.kv.data(), 2048) != 0 ||
                std::memcmp(ws.spec_snap.data() + off + 4096, s.gate.data(), 2048) != 0)
                child_scratch_ok = false;
        }
    }
    bool rec_journal_offsets_ok = ws.rec_used == ws.rec_journal.size() &&
                                  !ws.rec_journal.empty();
    for (const auto& e : ws.rec_journal) {
        const size_t base = kForkRecordJournalOff + size_t(e.slot) * kKvRecordBytes;
        if (base + kKvRecordBytes > kForkRecordJournalOff + kForkRecordJournalMax ||
            e.phys >= PagePool::kCapacity ||
            parent.pool.payload[e.phys].size() != kKvPageBytes) {
            rec_journal_offsets_ok = false;
            continue;
        }
        const auto& ppay = parent.pool.payload[e.phys];
        if (std::memcmp(ws.spec_snap.data() + base, ppay.data() + page_latent_off(e.index),
                        kLatentBytes) != 0 ||
            std::memcmp(ws.spec_snap.data() + base + kLatentBytes,
                        ppay.data() + page_key_off(e.index), kKeyBytes) != 0)
            rec_journal_offsets_ok = false;
    }
    check("E3 actual spec_snap journal, child parity scratch, record journal offsets exact",
          journal_offsets_ok && child_scratch_ok && rec_journal_offsets_ok &&
              journal_off(39, 575) + kWindowBytes == kJournalBytes &&
              kForkChildStateOff + 2 * kForkChildStateBytes <= kSpecSnapBytes,
          "journal_slices=" + fmt_u64(uint64_t(S) * kLayers) +
              " child_slices=12 rec_entries=" + fmt_u64(ws.rec_used));

    // E4: promotion winner scatter and no B leakage at all suffix slots/layers.
    bool scatter_ok = true;
    for (uint32_t j = 0; j < S; ++j) {
        const uint32_t pos = first_suffix_pos + j;
        for (uint32_t lyr = 0; lyr < kLayers; ++lyr) {
            const auto win_row = row_bytes(pos, plan.suffix[0][j], 1, lyr);
            const auto lose_row = row_bytes(pos, plan.suffix[1][j], 2, lyr);
            const size_t off = ring_local_off(lyr, pos % kWindow);
            if (std::memcmp(nw.state.ring.data() + off, win_row.data(), kWindowBytes) != 0 ||
                std::memcmp(nw.state.ring.data() + off, lose_row.data(), kWindowBytes) == 0)
                scatter_ok = false;
        }
    }
    check("E4 winner A promotion scatters only A; zero sibling B leakage",
          scatter_ok, "all 4 suffix slots x 40 layers");

    // E5: common-prefix ring slot and record bytes unchanged; page IDs for
    // pages before first_logical unchanged.
    const uint32_t prefix_pos = p0 - 1;
    const uint32_t prefix_layer = 0;
    const uint32_t prefix_slot = prefix_pos % kWindow;
    const bool prefix_ring_ok =
        std::memcmp(ring_slot_ptr(nw.state, prefix_layer, prefix_slot),
                    ring_slot_ptr(parent, prefix_layer, prefix_slot), kWindowBytes) == 0;
    const uint32_t page_log = prefix_pos / kPageTokens;
    const uint32_t prefix_rec_i = 192u + prefix_pos % kPageTokens;
    const uint8_t* parent_page = payload_record_ptr(parent, page_log);
    const uint8_t* new_page = payload_record_ptr(nw.state, page_log);
    bool prefix_record_ok = false;
    if (parent_page && new_page) {
        const Record expected = page_record_bytes(3, prefix_pos, 0, parent.pos_tokens[prefix_pos],
                                                  0);
        prefix_record_ok = record_equal(new_page, prefix_rec_i, expected) &&
                           std::memcmp(new_page + page_key_off(prefix_rec_i),
                                       parent_page + page_key_off(prefix_rec_i), kKeyBytes) == 0;
    }
    check("E5 common-prefix ring slot and page record bytes never overwritten",
          prefix_ring_ok && prefix_record_ok && nw.diag.prefix_ok,
          "slot=" + fmt_u64(prefix_slot) + " page=" + fmt_u64(page_log) +
              " rec=" + fmt_u64(prefix_rec_i));

    // E6: uncommitted suffix restore (first reject kept=T): ring and page records
    // return to pre-step bytes, not either sibling.
    const uint32_t miss_kept = T;
    const auto miss = run_fork_transaction(parent, plan, miss_kept, Winner::A, terminal, 0, ws);
    const auto miss_ref = build_reference(parent, plan, miss_kept, Winner::A, terminal, 0);
    bool uncommitted_ring_ok = true;
    bool uncommitted_rec_ok = true;
    for (uint32_t j = 0; j < S; ++j) {
        const uint32_t pos = first_suffix_pos + j;
        const uint32_t sslot = pos % kWindow;
        for (uint32_t lyr = 0; lyr < kLayers; ++lyr) {
            if (std::memcmp(ring_slot_ptr(miss.state, lyr, sslot),
                            ring_slot_ptr(parent, lyr, sslot), kWindowBytes) != 0)
                uncommitted_ring_ok = false;
        }
        const uint32_t logical = pos / kPageTokens;
        const uint32_t full_i = 192u + pos % kPageTokens;
        const uint8_t* pay = payload_record_ptr(miss.state, logical);
        const uint8_t* ppay = payload_record_ptr(parent, logical);
        const Record a_full = page_record_bytes(3, pos, 0, plan.suffix[0][j], 1);
        const Record b_full = page_record_bytes(3, pos, 0, plan.suffix[1][j], 2);
        if (!ppay || !record_zero(pay, full_i) ||
            !record_same_bytes(pay, full_i, ppay, full_i) ||
            record_equal(pay, full_i, a_full) || record_equal(pay, full_i, b_full))
            uncommitted_rec_ok = false;
        if (pos & 1u) {
            const uint32_t prev_a = j == 0 ? plan.trunk_tokens.back()
                                           : plan.suffix[0][j - 1];
            const uint32_t prev_b = j == 0 ? plan.trunk_tokens.back()
                                           : plan.suffix[1][j - 1];
            for (uint32_t s = 0; s < 3; ++s) {
                const uint32_t i = 64u * s + ((pos / 2u) % 64u);
                const Record a_half =
                    page_record_bytes(s, pos, prev_a, plan.suffix[0][j], 1);
                const Record b_half =
                    page_record_bytes(s, pos, prev_b, plan.suffix[1][j], 2);
                if (!record_zero(pay, i) || !record_same_bytes(pay, i, ppay, i) ||
                    record_equal(pay, i, a_half) || record_equal(pay, i, b_half))
                    uncommitted_rec_ok = false;
            }
        }
    }
    check("E6 uncommitted suffix restored to pre-step ring/page records, not siblings",
          uncommitted_ring_ok && uncommitted_rec_ok &&
              diff_states(miss.state, miss_ref).empty() && miss.diag.prefix_ok,
          "kept=T=" + fmt_u64(miss_kept) + " ring_ok=" +
              (uncommitted_ring_ok ? "yes" : "no") + " rec_ok=" +
              (uncommitted_rec_ok ? "yes" : "no"));

    // E7: comp parity witness using kept=1 (only parity of pos 200 touched);
    // untouched parity slice stays parent, touched slice equals reference.
    const uint32_t one_kept = 1;
    const auto one = run_fork_transaction(parent, plan, one_kept, Winner::A, terminal, 0, ws);
    const auto one_ref = build_reference(parent, plan, one_kept, Winner::A, terminal, 0);
    const uint32_t touched_parity = p0 & 1u;
    const uint32_t untouched_parity = touched_parity ^ 1u;
    bool comp_witness_ok = diff_states(one.state, one_ref).empty();
    for (uint32_t c = 0; c < 3; ++c) {
        const size_t base = size_t(c) * 8192;
        for (uint32_t which = 0; which < 2; ++which) {
            const size_t to = base + size_t(which) * 4096 + size_t(touched_parity) * 2048;
            const size_t uo = base + size_t(which) * 4096 + size_t(untouched_parity) * 2048;
            if (std::memcmp(one.state.comp_state.data() + to,
                            one_ref.comp_state.data() + to, 2048) != 0)
                comp_witness_ok = false;
            if (std::memcmp(one.state.comp_state.data() + uo,
                            parent.comp_state.data() + uo, 2048) != 0)
                comp_witness_ok = false;
        }
    }
    const bool touched_diff_parent =
        std::memcmp(one.state.comp_state.data(), parent.comp_state.data(), 2048) != 0 ||
        std::memcmp(one.state.comp_state.data() + 4096, parent.comp_state.data() + 4096,
                    2048) != 0;
    check("E7 private parity slices: touched parity exact/modified, untouched parity unchanged",
          comp_witness_ok && touched_diff_parent && one.counters.comp_promote_w == 12288,
          "kept=1 touched_parity=" + fmt_u64(touched_parity) +
              " untouched_parity=" + fmt_u64(untouched_parity) +
              " comp_promote=" + fmt_u64(one.counters.comp_promote_w));

    // E8: committed page-record modified-byte witness + page seam allocation witness.
    const uint32_t witness_pos = p0 + T; // 202, page 1 record 266
    const uint32_t witness_logical = witness_pos / kPageTokens;
    const uint32_t witness_i = 192u + witness_pos % kPageTokens;
    const uint8_t* nw_page = payload_record_ptr(nw.state, witness_logical);
    const uint8_t* ref_page = payload_record_ptr(ref, witness_logical);
    const uint8_t* par_page = payload_record_ptr(parent, witness_logical);
    const Record win_rec = page_record_bytes(3, witness_pos, 0, plan.suffix[0][0], 1);
    const Record lose_rec = page_record_bytes(3, witness_pos, 0, plan.suffix[1][0], 2);
    const bool page_witness_ok =
        nw_page && ref_page && par_page && record_equal(nw_page, witness_i, win_rec) &&
        record_equal(ref_page, witness_i, win_rec) &&
        !record_equal(nw_page, witness_i, lose_rec) &&
        !record_equal(nw_page, witness_i, page_record_bytes(3, witness_pos, 0, 0, 0)) &&
        std::memcmp(nw_page + page_latent_off(witness_i), par_page + page_latent_off(witness_i),
                    kLatentBytes) != 0;
    check("E8 modified-byte witness: committed page record equals serial winner, not parent/loser",
          page_witness_ok,
          "logical=" + fmt_u64(witness_logical) + " rec=" + fmt_u64(witness_i) +
              " latent_off=" + fmt_u64(page_latent_off(witness_i)));

    // E9: seam p0=128 allocates page1 at commit; p0=126 kept=2 allocates then
    // releases page1 (position-span allocation with no committed page token).
    ForkPlan plan128, plan126;
    make_fork_plan(parents.get(128), 128, 1, 4, 111, plan128);
    make_fork_plan(parents.get(126), 126, 1, 4, 112, plan126);
    const auto r128 = run_fork_transaction(parents.get(128), plan128, 2, Winner::A, 9001, 0, ws);
    const auto ref128 = build_reference(parents.get(128), plan128, 2, Winner::A, 9001, 0);
    const auto r126 = run_fork_transaction(parents.get(126), plan126, 2, Winner::A, 9002, 0, ws);
    const auto ref126 = build_reference(parents.get(126), plan126, 2, Winner::A, 9002, 0);
    const bool seam_witness_ok =
        diff_states(r128.state, ref128).empty() && diff_states(r126.state, ref126).empty() &&
        r128.state.pages[1] != kInvalidPage && parents.get(128).pages[1] == kInvalidPage &&
        r128.state.pages[1] == ref128.pages[1] && r126.state.pages[1] == kInvalidPage &&
        r126.state.page_table_dev[1] == kInvalidPage && r126.counters.page_alloc == 1 &&
        r126.counters.page_release == 1 && r126.counters.launches() == 3;
    check("E9 page seam alloc/release witness: p0=128 page1 kept; p0=126 page1 released",
          seam_witness_ok,
          "p128_page1=" + fmt_u64(r128.state.pages[1]) + " p126_page1=invalid alloc/release=" +
              fmt_u64(r126.counters.page_alloc) + "/" + fmt_u64(r126.counters.page_release) +
              " launches=" + fmt_u64(r126.counters.launches()));

    // ---- negative controls ----
    // NC1: stale per-step map reuse (poisoned journal) must mismatch; clean reset exact.
    ForkPlan plan_stale;
    make_fork_plan(parent, p0, C, S, 92, plan_stale);
    const auto clean0 =
        run_fork_transaction(parent, plan_stale, 0, Winner::A, 8902, 0, ws);
    const bool clean0_ok = diff_states(clean0.state, parent).empty();
    const auto saved_ring = ws.ring_journal;
    const auto saved_rec = ws.rec_journal;
    ws.begin_step();
    ws.ring_journal = saved_ring;
    ws.rec_journal = saved_rec;
    for (const auto& e : saved_rec) {
        const size_t base = kForkRecordJournalOff + size_t(e.slot) * kKvRecordBytes;
        if (base + kKvRecordBytes <= kForkRecordJournalOff + kForkRecordJournalMax)
            std::memset(ws.spec_snap.data() + base, 0xEE, kKvRecordBytes);
    }
    for (uint32_t s = 0; s < kWindow; ++s) {
        if (saved_ring[s] >= 0) {
            const uint32_t row = uint32_t(saved_ring[s]);
            for (uint32_t lyr = 0; lyr < kLayers; ++lyr) {
                if (journal_off(lyr, row) + kWindowBytes <= kJournalBytes)
                    std::memset(ws.spec_snap.data() + journal_off(lyr, row), 0xEE,
                                kWindowBytes);
            }
        }
    }
    RunOptions stale_opts;
    stale_opts.reset_workspace = false;
    const auto stale_run =
        run_fork_transaction(parent, plan_stale, 0, Winner::A, 8902, 0, ws, stale_opts);
    const auto d_stale = diff_states(stale_run.state, parent);
    const auto clean1 =
        run_fork_transaction(parent, plan_stale, 0, Winner::A, 8902, 0, ws);
    check("NC1 stale per-step journal maps are detected; clean reset exact",
          clean0_ok && !d_stale.empty() && d_stale.ring_slices > 0 &&
              diff_states(clean1.state, parent).empty(),
          "stale=" + d_stale.summary());

    // NC2: common-prefix/trunk overwrite when suffix offset ignores C.
    ForkPlan plan_bug;
    make_fork_plan(parent, p0, C, S, 93, plan_bug);
    RunOptions bug_opts;
    bug_opts.control_offset_no_common = true;
    const auto bug =
        run_fork_transaction(parent, plan_bug, 2, Winner::A, 8903, 0, ws, bug_opts);
    const auto bug_ref = build_reference(parent, plan_bug, 2, Winner::A, 8903, 0);
    const auto d_bug = diff_states(bug.state, bug_ref);
    const auto trunk_row = row_bytes(p0, plan_bug.trunk_tokens[0], 0, 0);
    const bool trunk_corrupted =
        std::memcmp(ring_slot_ptr(bug.state, 0, p0 % kWindow), trunk_row.data(),
                    kWindowBytes) != 0;
    check("NC2 restore offset ignoring C corrupts committed trunk/prefix (detected)",
          !d_bug.empty() && d_bug.ring_slices > 0 && trunk_corrupted,
          "bug=" + d_bug.summary());

    // NC3: V spec_valid_rows floor=1 advances processed with 0 emitted.
    ForkPlan plan_floor;
    make_fork_plan(parent, p0, C, S, 94, plan_floor);
    const uint32_t floor_valid = spec_valid_rows(plan_floor.row_count, 0);
    const auto floor_run = run_v_baseline(parent, plan_floor, 0, Winner::A, 8904, 0, ws,
                                          false, true, floor_valid);
    const auto d_floor = diff_states(floor_run.state, parent);
    const bool floor_bug = floor_valid == 1 && d_floor.processed_diff &&
                           d_floor.processed_a == p0 + 1 && d_floor.processed_b == p0 &&
                           !d_floor.emitted_tokens_diff && d_floor.pos_tokens_diff &&
                           d_floor.pos_a == p0 + 1 && d_floor.pos_b == p0;
    check("NC3 V spec_valid_rows(rows,0)=1 advances processed with zero emitted (detected)",
          floor_bug, "valid_rows=" + fmt_u64(floor_valid) + " " + d_floor.summary());

    // NC4: row-span vs position-span page over-count and OOB sweep for R=16.
    uint64_t over = 0, oob = 0, valid_oob = 0;
    const uint32_t R16 = kHybridMaxRows;
    const uint32_t span_len_16 = 14; // C=13,S=1: max pos p0+14
    for (uint32_t start = 0; start < kContextMax; ++start) {
        const uint32_t lv = (start + R16 - 1u) / kPageTokens;
        const uint32_t ls = (start + span_len_16) / kPageTokens;
        if (lv > ls) ++over;
        if (lv >= uint32_t(kPageTableStride)) {
            ++oob;
            if (uint64_t(start) + span_len_16 < kContextMax) ++valid_oob;
        }
    }
    check("NC4 V row-span page snapshot over-counts and reads past table (R=16)",
          over > 0 && oob > 0 && valid_oob > 0,
          "over=" + fmt_u64(over) + "/" + fmt_u64(kContextMax) + " oob=" +
              fmt_u64(oob) + " valid_span_oob=" + fmt_u64(valid_oob));

    // NC5: dirty workspace reuse across 3 consecutive fork steps exact.
    State child = build_parent(200);
    bool reuse_ok = true;
    std::string reuse_detail = "steps=3";
    for (uint32_t step = 0; step < 3; ++step) {
        ForkPlan step_plan;
        const uint32_t Cstep = 1u + (step % 2u);
        const Winner w = step % 2u == 0 ? Winner::A : Winner::B;
        if (!make_fork_plan(child, child.processed, Cstep, 4, 95u + step, step_plan)) {
            reuse_ok = false;
            reuse_detail = "plan failed";
            break;
        }
        const uint32_t kept_step = 1u + step;
        const uint32_t term = 8910u + step;
        const auto res = run_fork_transaction(child, step_plan, kept_step, w, term, 0, ws);
        const auto ref_step =
            build_reference(child, step_plan, kept_step, w, term, 0);
        const auto d = diff_states(res.state, ref_step);
        if (!d.empty() || !res.diag.prefix_ok) {
            reuse_ok = false;
            reuse_detail = "step=" + fmt_u64(step) + " " + d.summary();
            break;
        }
        child = res.state;
    }
    check("NC5 dirty workspace reuse across 3 consecutive fork steps exact", reuse_ok,
          reuse_detail);

}

static void section_f() {
    emit("");
    emit("== F. summary ==");
    emit("  evidence: L1 math + L2 simulation + L3 CPU host prototype; synthetic words only");
    emit("  no GPU/device execution, no native arithmetic parity, no inference speed claim");
}

int main() {
    const auto t_start = std::chrono::steady_clock::now();
    emit("d228 native C++ fork journal -- synthetic CPU host model at V spec_snap offsets");
    emit("constants: layers=40 window=128 window_bytes=528 spec_batch_rows=576 slots=256");
    emit("supported: one fork/two children, legal hybrid R=1+C+2S<=16; S=127/S=287 unsupported");

    int rc = 0;
    {
        auto t_sec = std::chrono::steady_clock::now();
        section_a();
        std::cerr << "section_a_s=" << std::fixed << std::setprecision(6)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sec)
                         .count()
                  << "\n";

        ParentCache parents;
        ForkWorkspace ws;

        t_sec = std::chrono::steady_clock::now();
        section_b(parents, ws);
        std::cerr << "section_b_s="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sec)
                         .count()
                  << "\n";

        t_sec = std::chrono::steady_clock::now();
        const auto records = section_c(parents, ws);
        std::cerr << "section_c_s="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sec)
                         .count()
                  << "\n";

        t_sec = std::chrono::steady_clock::now();
        section_d(records, ws);
        std::cerr << "section_d_s="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sec)
                         .count()
                  << "\n";

        t_sec = std::chrono::steady_clock::now();
        section_e(parents, ws);
        std::cerr << "section_e_s="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sec)
                         .count()
                  << "\n";

        section_f();
        emit("");
        emit("CHECKS total=" + fmt_u64(uint64_t(g_checks)) + " failures=" +
             fmt_u64(uint64_t(g_failures)));
        if (g_failures) {
            emit("FAILED checks=" + fmt_u64(uint64_t(g_failures)));
            rc = 1;
        }
    } // include cleanup/destruction of all cached states and workspace in timing
    const double total_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cerr << "total_elapsed_s=" << std::fixed << std::setprecision(6) << total_s << "\n";
    return rc;
}
