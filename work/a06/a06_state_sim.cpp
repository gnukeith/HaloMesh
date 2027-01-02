// a06_state_sim.cpp -- differential state simulator for HaloMesh speculative rejection.
// Models reference-v8 (read-only input) persistent per-sequence state and compares three
// protocols on identical scripted steps:
//   A  reference-v8: pre-forward snapshot, fused ring write + journal, restore + replay
//   T  transactional prefix commit: deferred ring commit, exact two-row compressor commit
//   C  oracle: re-execute the step with count = valid on a clone of the pre-step state
// Every persistent value is a 64-bit content tag, so equality is bit-exact.
// Development CPU only.  Build: g++ -O2 -std=c++20 a06_state_sim.cpp -o a06_state_sim

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---- constants mirrored from reference-v8 ---------------------------------
constexpr unsigned kLayers = 40;              // runtime_internal.hpp:40
constexpr unsigned kWindow = 128;             // runtime_internal.hpp:56
constexpr unsigned kWindowBytes = 528;        // halomesh_kernels.h:262
constexpr unsigned kKVDim = 512;              // runtime_internal.hpp:45
constexpr unsigned kSpecMaxRows = 513;        // runtime_internal.hpp:124
constexpr unsigned kSpecBatchRows = 576;      // runtime_internal.hpp:110
constexpr unsigned kPageTableStride = 8192;   // runtime_internal.hpp:136
constexpr unsigned kCtxMax = 1048576;         // halomesh_kernels.h:247
constexpr unsigned kComp = 3;                 // compressors on layers 2, 8, 20
constexpr unsigned kCommitRows = kWindow;     // a step can leave at most kWindow rows in the ring
constexpr unsigned kGroupsPerPage = kWindow / 2;  // ratio-2 sparse groups per page
constexpr uint32_t kNone = UINT32_MAX;

using Tag = uint64_t;
static Tag mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
static Tag row_tag(uint32_t seq, uint32_t pos, uint32_t tok, unsigned layer) {
    return mix64((uint64_t(seq) << 40) ^ (uint64_t(pos) << 12) ^ uint64_t(tok) ^
                 (uint64_t(layer) << 56) ^ 0xA5ULL);
}
static Tag latent_tag(uint32_t seq, uint32_t pos0, uint32_t tok0, uint32_t tok1) {
    return mix64((uint64_t(seq) << 40) ^ (uint64_t(pos0) << 12) ^ uint64_t(tok0) ^
                 (uint64_t(tok1) << 32) ^ 0x5AULL);
}
static uint32_t target_fn(uint32_t seq, uint32_t pos, uint32_t tok) {
    return uint32_t(mix64((uint64_t(seq) << 32) ^ (uint64_t(pos) << 8) ^ tok ^ 0x1234ULL) % 129280u);
}

// ---- physical page pool ---------------------------------------------------
struct Pool {
    std::vector<int> ref;
    std::vector<uint32_t> free_list;
    std::vector<std::array<Tag, kWindow>> content;
    uint32_t acquire() {
        if (free_list.empty()) {
            ref.push_back(0);
            content.push_back({});
            free_list.push_back(uint32_t(ref.size() - 1));
        }
        uint32_t p = free_list.back();
        free_list.pop_back();
        ++ref[p];
        return p;
    }
    void release(uint32_t p) {
        if (p == kNone || ref[p] == 0) { std::printf("FATAL double release %u\n", p); std::exit(2); }
        if (--ref[p] == 0) free_list.push_back(p);
    }
};

// ---- persistent per-sequence state ---------------------------------------
struct Seq {
    uint32_t id = 0;
    int slot = -1;
    bool active = false;
    uint32_t processed = 0;                 // KV covers [0, processed)
    uint32_t emitted = 0;
    uint32_t pending_tok = 0;               // last emitted token, at position == processed
    bool finished = false;
    std::vector<Tag> ring;                  // [kLayers * kWindow]
    std::vector<uint32_t> pages, pages_dev; // host mirror + device table
    Tag comp[kComp][2][2]{};                // [compressor][parity][0=kv,1=gate]
    int64_t eng[3] = {-1, -1, -1};
    std::vector<uint32_t> tok;              // committed token per position
    Tag mtp[kComp * kWindow]{};             // drafter predecessor window
    Tag prev_x = 0;
    uint32_t prev_pos = 0;
    Tag prev_topk[kComp]{};
    bool prev_valid = false;

    void init(uint32_t seq_id, int sl) {
        id = seq_id; slot = sl; active = true;
        processed = emitted = pending_tok = 0; finished = false;
        ring.assign(size_t(kLayers) * kWindow, 0);
        pages.assign(kPageTableStride, kNone);
        pages_dev.assign(kPageTableStride, kNone);
        for (auto &c : comp) for (auto &p : c) p[0] = p[1] = 0;
        eng[0] = eng[1] = eng[2] = -1;
        tok.clear();
        std::memset(mtp, 0, sizeof(mtp));
        prev_x = 0; prev_pos = 0; prev_valid = false;
        for (auto &t : prev_topk) t = 0;
    }
};

struct Acct {
    uint64_t journal_write = 0, restore_read = 0, restore_write = 0;
    uint64_t ring_write = 0, retain_write = 0;
    uint64_t commit_read = 0, commit_write = 0;
    uint64_t comp_snapshot = 0, comp_restore = 0, comp_anchor = 0, comp_commit = 0;
    uint64_t comp_save = 0;   // per-row kv/gate projections kept for the rollback
    uint64_t comp_replay_rows = 0, comp_replay_launches = 0;
    uint64_t page_patch_launches = 0, launches = 0;
    uint64_t rejected_rows = 0;
    uint64_t total() const {
        return journal_write + restore_read + restore_write + commit_read + commit_write +
               ring_write + retain_write + comp_save +
               comp_snapshot + comp_restore + comp_anchor + comp_commit;
    }
    void add(const Acct &o) {
        journal_write += o.journal_write; restore_read += o.restore_read; restore_write += o.restore_write;
        ring_write += o.ring_write; retain_write += o.retain_write;
        commit_read += o.commit_read; commit_write += o.commit_write;
        comp_snapshot += o.comp_snapshot; comp_restore += o.comp_restore;
        comp_anchor += o.comp_anchor; comp_commit += o.comp_commit; comp_save += o.comp_save;
        comp_replay_rows += o.comp_replay_rows; comp_replay_launches += o.comp_replay_launches;
        page_patch_launches += o.page_patch_launches; launches += o.launches;
        rejected_rows += o.rejected_rows;
    }
};

// ---- reference helpers copied from reference-v8 --------------------------
static inline uint32_t spec_valid_rows(uint32_t rows, uint32_t emitted) {      // hpp:1671
    uint32_t v = emitted;
    if (v == 0) v = 1;
    if (v > rows) v = rows;
    return v;
}
static inline uint32_t greedy_commit_count(const uint32_t *target, const uint32_t *drafts,
                                           uint32_t rows, uint32_t remaining, uint32_t eos) {  // hpp:1667
    const auto limit = std::min(rows, remaining);
    for (uint32_t r = 0; r < limit; ++r)
        if ((eos && target[r] == eos) || (r + 1 < rows && target[r] != drafts[r])) return r + 1;
    return limit;
}
static inline unsigned journal_restore_count(unsigned rejected) {              // hpp:1697
    return rejected < kWindow ? rejected : kWindow;
}
static void eng_hist_step(int64_t hist[3], int64_t comp) {                     // math.cpp:693
    hist[2] = hist[1]; hist[1] = hist[0]; hist[0] = comp;
}
static int64_t eng_comp(uint32_t token) { return int64_t(1000 + token % 4096); }

struct SpecPages {                                                            // hpp:1710
    uint32_t start, last;
    std::array<uint32_t, 1 + (kSpecMaxRows - 1 + kWindow - 1) / kWindow> original{};
    SpecPages(const std::vector<uint32_t> &pages, uint32_t pos, uint32_t rows)
        : start(pos), last((pos + rows - 1) / kWindow) {
        std::copy_n(pages.data() + start / kWindow, last - start / kWindow + 1, original.begin());
    }
    bool rollback(std::vector<uint32_t> &pages, Pool &pool, uint32_t keep) const {
        bool changed = false;
        for (unsigned p = (start + keep - 1) / kWindow + 1; p <= last; ++p) {
            if (original[p - start / kWindow] != kNone || pages[p] == kNone) continue;
            pool.release(pages[p]);
            pages[p] = kNone;
            changed = true;
        }
        return changed;
    }
};

struct Outcome { uint32_t valid = 0; std::vector<uint32_t> emitted; };

static Outcome verify(const std::vector<uint32_t> &target, const std::vector<uint32_t> &drafts,
                      unsigned count, uint32_t remaining, uint32_t eos, bool greedy) {
    Outcome o;
    if (greedy) {
        uint32_t n = greedy_commit_count(target.data(), drafts.data(), count, remaining, eos);
        for (uint32_t r = 0; r < n; ++r) o.emitted.push_back(target[r]);
        o.valid = spec_valid_rows(count, uint32_t(o.emitted.size()));
        return o;
    }
    uint32_t want = std::min<uint32_t>(count, remaining);
    for (uint32_t r = 0; r < want; ++r) {
        if (o.emitted.size() >= remaining) break;
        o.emitted.push_back(target[r]);
        if (r + 1 < count) {
            if (target[r] == drafts[r]) { if (eos && target[r] == eos) break; continue; }
            break;
        }
    }
    o.valid = spec_valid_rows(count, uint32_t(o.emitted.size()));
    return o;
}

// ---- read checks ---------------------------------------------------------
struct Reader {
    const Seq &s;
    Pool &pool;
    const std::vector<uint32_t> &tokens;
    uint32_t p0;
    unsigned count;
    std::vector<std::string> *errors;
    uint32_t tok_at(uint32_t pos) const { return pos < p0 ? s.tok[pos] : tokens[pos - p0]; }
    void fail(const std::string &m) { if (errors) errors->push_back(m); }

    void ring_reads() const {
        for (unsigned r = 0; r < count; ++r) {
            uint32_t pos = p0 + r;
            uint32_t lo = pos >= kWindow - 1 ? pos - (kWindow - 1) : 0;
            for (unsigned layer = 0; layer < kLayers; layer += 5)
                for (uint32_t q = lo; q < p0; ++q) {
                    Tag got = s.ring[size_t(layer) * kWindow + q % kWindow];
                    Tag want = row_tag(s.id, q, s.tok[q], layer);
                    if (got != want) {
                        char b[192];
                        std::snprintf(b, sizeof b, "ring stale seq=%u layer=%u pos=%u", s.id, layer, q);
                        const_cast<Reader *>(this)->fail(b);
                        return;
                    }
                }
        }
    }
    void latent_reads() const {
        for (unsigned r = 0; r < count; ++r) {
            uint32_t pos = p0 + r;
            for (uint32_t q : {uint32_t(0), pos / 2, pos > 0 ? pos - 1 : 0, pos > 1 ? pos - 2 : 0}) {
                if (q >= pos) continue;
                uint32_t g = q / 2;
                if (!(g < (pos + 1) / 2)) continue;               // causal mask, runtime_ops.hip:1040
                uint32_t page = s.pages[g / kGroupsPerPage];
                if (page == kNone) {
                    char b[128];
                    std::snprintf(b, sizeof b, "latent read of unmapped page seq=%u pos=%u", s.id, q);
                    const_cast<Reader *>(this)->fail(b);
                    return;
                }
                Tag got = pool.content[page][g % kGroupsPerPage];
                Tag want = latent_tag(s.id, 2 * g, tok_at(2 * g), tok_at(2 * g + 1));
                if (got != want) {
                    char b[192];
                    std::snprintf(b, sizeof b, "latent stale seq=%u group=%u", s.id, g);
                    const_cast<Reader *>(this)->fail(b);
                    return;
                }
            }
        }
    }
};

// ---- forward writes ------------------------------------------------------
struct Forward {
    Seq &s;
    Pool &pool;
    uint32_t p0;
    const std::vector<uint32_t> &tokens;
    unsigned count;
    bool write_ring;
    bool ring_tail_only;
    std::vector<Tag> *journal;
    std::vector<Tag> *commit_buf;
    uint32_t journal_row0;
    Acct *acct;

    void run() {
        uint32_t first = p0 / kWindow, last = (p0 + count - 1) / kWindow;
        for (uint32_t idx = first; idx <= last; ++idx)
            if (s.pages[idx] == kNone) {
                uint32_t pg = pool.acquire();
                s.pages[idx] = pg;
                s.pages_dev[idx] = pg;
            }
        if (journal) {
            for (unsigned j = 0; j < count; ++j) {
                uint32_t pos = p0 + j;
                for (unsigned l = 0; l < kLayers; ++l) {
                    Tag old;
                    if (pos < kWindow) old = 0;
                    else if (j < kWindow) old = s.ring[size_t(l) * kWindow + pos % kWindow];
                    else old = row_tag(s.id, p0 + j - kWindow, tokens[j - kWindow], l);
                    (*journal)[size_t(l) * kSpecBatchRows + journal_row0 + j] = old;
                }
                acct->journal_write += uint64_t(kLayers) * kWindowBytes;
            }
        }
        if (commit_buf)
            for (unsigned j = 0; j < count; ++j) {
                for (unsigned l = 0; l < kLayers; ++l)
                    (*commit_buf)[size_t(l) * kSpecBatchRows + journal_row0 + j] =
                        row_tag(s.id, p0 + j, tokens[j], l);
                acct->retain_write += uint64_t(kLayers) * kWindowBytes;
            }
        if (write_ring) {
            acct->ring_write += uint64_t(count) * kLayers * kWindowBytes;
            unsigned from = (ring_tail_only && count > kWindow) ? count - kWindow : 0;
            for (unsigned j = from; j < count; ++j) {
                uint32_t pos = p0 + j;
                for (unsigned l = 0; l < kLayers; ++l)
                    s.ring[size_t(l) * kWindow + pos % kWindow] = row_tag(s.id, pos, tokens[j], l);
            }
        }
        for (unsigned r = 0; r < count; ++r) {
            uint32_t pos = p0 + r;
            if (!(pos & 1u)) continue;
            uint32_t g = pos / 2;
            uint32_t page = s.pages[g / kGroupsPerPage];
            uint32_t t0 = (pos - 1 >= p0) ? tokens[r - 1] : s.tok[pos - 1];
            pool.content[page][g % kGroupsPerPage] = latent_tag(s.id, pos - 1, t0, tokens[r]);
        }
        acct->comp_save += uint64_t(count) * kComp * 2 * kKVDim * 4;   // spec_comp_save
        for (unsigned c = 0; c < kComp; ++c)
            for (unsigned r = count > 1 ? count - 2 : 0; r < count; ++r) {
                unsigned par = (p0 + r) & 1u;
                s.comp[c][par][0] = row_tag(s.id, p0 + r, tokens[r], 100 + c);
                s.comp[c][par][1] = row_tag(s.id, p0 + r, tokens[r], 200 + c);
            }
        for (unsigned r = 0; r < count; ++r) eng_hist_step(s.eng, eng_comp(tokens[r]));
    }
};

static void save_predecessor(Seq &s, uint32_t p0, const std::vector<uint32_t> &tokens, unsigned rows) {
    for (unsigned st = 0; st < kComp; ++st) {
        unsigned n = std::min<unsigned>(rows, kWindow);
        for (unsigned i = 0; i < n; ++i) {
            uint32_t pos = p0 + rows - n + i;
            s.mtp[st * kWindow + pos % kWindow] = row_tag(s.id, pos, tokens[rows - n + i], 300 + st);
        }
    }
    s.prev_x = row_tag(s.id, p0 + rows - 1, tokens[rows - 1], 400);
    s.prev_pos = p0 + rows - 1;
    for (unsigned st = 0; st < kComp; ++st)
        s.prev_topk[st] = row_tag(s.id, p0 + rows - 1, tokens[rows - 1], 500 + st);
    s.prev_valid = true;
}

enum class Backend { Reference, Transactional, Oracle };

static bool g_tail_only = false;   // multi path writes only the last kWindow ring rows

struct Mutant {
    bool no_anchor = false;          // T forgets the untouched parity slot
    bool restore_off_by_one = false; // A restores one row too many
    bool commit_extra_row = false;   // T commits the first rejected row too
    bool commit_reverse = false;     // T commits rows in decreasing order
};

struct StepResult { Acct acct; std::vector<std::string> errors; };

static StepResult run_step(Backend be, Seq &s, Pool &pool, uint32_t p0,
                           const std::vector<uint32_t> &tokens, unsigned count,
                           const Outcome &out, uint32_t row0, std::vector<Tag> *shared_journal,
                           std::vector<Tag> *shared_commit, const Mutant &m) {
    StepResult res;
    Acct &acct = res.acct;
    const unsigned fc = (be == Backend::Oracle) ? out.valid : count;
    if (fc == 0) return res;
    if (uint64_t(p0) + fc > kCtxMax) { res.errors.push_back("capacity: step exceeds HM_CONTEXT_MAX"); return res; }

    std::vector<Tag> local_journal;
    std::vector<Tag> *journal = nullptr;
    if (be == Backend::Reference) {
        journal = shared_journal ? shared_journal : &local_journal;
        if (!shared_journal) local_journal.assign(size_t(kLayers) * kSpecBatchRows, 0);
    }
    std::vector<Tag> local_commit;
    std::vector<Tag> *commit_buf = nullptr;
    if (be == Backend::Transactional) {
        if (shared_commit) commit_buf = shared_commit;
        else { local_commit.assign(size_t(kLayers) * kSpecBatchRows, 0); commit_buf = &local_commit; }
    }

    SpecPages snap(s.pages, p0, fc);
    int64_t hist_snap[3] = {s.eng[0], s.eng[1], s.eng[2]};
    Tag comp_snap[kComp][2][2];
    Tag anchor[kComp][2];
    std::memcpy(comp_snap, s.comp, sizeof comp_snap);
    if (be == Backend::Reference) { acct.comp_snapshot += uint64_t(kComp) * 4 * kKVDim * 4; acct.launches += 1; }
    if (be == Backend::Transactional) {
        unsigned par = (p0 + 1) & 1u;
        for (unsigned c = 0; c < kComp; ++c) { anchor[c][0] = s.comp[c][par][0]; anchor[c][1] = s.comp[c][par][1]; }
        if (!m.no_anchor) acct.comp_anchor += uint64_t(kComp) * 2 * kKVDim * 4;
        acct.launches += 1;
    }

    Reader rd{s, pool, tokens, p0, fc, &res.errors};
    rd.ring_reads();

    Forward f{s, pool, p0, tokens, fc, be != Backend::Transactional, g_tail_only,
                journal, commit_buf, row0, &acct};
    f.run();
    rd.latent_reads();

    const uint32_t valid = out.valid;
    if (be == Backend::Oracle) {
        save_predecessor(s, p0, tokens, valid);
    } else if (be == Backend::Reference) {
        if (valid < fc) {
            unsigned rows = journal_restore_count(fc - valid);
            if (m.restore_off_by_one && rows < fc - valid) ++rows;
            for (unsigned j = 0; j < rows; ++j) {
                uint32_t pos = p0 + valid + j;
                for (unsigned l = 0; l < kLayers; ++l)
                    s.ring[size_t(l) * kWindow + pos % kWindow] =
                        (*journal)[size_t(l) * kSpecBatchRows + row0 + valid + j];
                acct.restore_read += uint64_t(kLayers) * kWindowBytes;
                acct.restore_write += uint64_t(kLayers) * kWindowBytes;
            }
            if (rows) acct.launches += 1;
            std::memcpy(s.comp, comp_snap, sizeof comp_snap);
            acct.comp_restore += uint64_t(kComp) * 4 * kKVDim * 4;
            acct.launches += 1;
            for (unsigned c = 0; c < kComp; ++c) {
                for (unsigned r = valid > 1 ? valid - 2 : 0; r < valid; ++r) {
                    unsigned par = (p0 + r) & 1u;
                    s.comp[c][par][0] = row_tag(s.id, p0 + r, tokens[r], 100 + c);
                    s.comp[c][par][1] = row_tag(s.id, p0 + r, tokens[r], 200 + c);
                }
                acct.comp_replay_rows += valid;
                acct.comp_replay_launches += 1;
                acct.launches += 1;
            }
            if (snap.rollback(s.pages, pool, valid))
                for (unsigned p = (p0 + valid - 1) / kWindow + 1; p <= snap.last; ++p) {
                    s.pages_dev[p] = s.pages[p];
                    acct.page_patch_launches += 1;
                    acct.launches += 1;
                }
            for (int i = 0; i < 3; ++i) s.eng[i] = hist_snap[i];
            for (uint32_t r = 0; r < valid; ++r) eng_hist_step(s.eng, eng_comp(tokens[r]));
        }
        save_predecessor(s, p0, tokens, valid);
    } else {
        unsigned lo = valid > kCommitRows ? valid - kCommitRows : 0;   // last accepted row per ring slot
        if (m.commit_reverse) lo = 0;                                    // mutant: every accepted row
        unsigned hi = (m.commit_extra_row && valid < fc) ? valid + 1 : valid;
        auto commit_row = [&](unsigned j) {
            uint32_t pos = p0 + j;
            for (unsigned l = 0; l < kLayers; ++l)
                s.ring[size_t(l) * kWindow + pos % kWindow] =
                    (*commit_buf)[size_t(l) * kSpecBatchRows + row0 + j];
            acct.commit_read += uint64_t(kLayers) * kWindowBytes;
            acct.commit_write += uint64_t(kLayers) * kWindowBytes;
        };
        if (!m.commit_reverse) { for (unsigned j = lo; j < hi; ++j) commit_row(j); }
        else { for (unsigned j = hi; j-- > lo;) commit_row(j); }
        if (hi > lo) acct.launches += 1;
        if (valid < fc) {
            // The forward already left the last two rows of the full step in the
            // state; only a truncated commit needs the exact two-row rewrite.
            for (unsigned c = 0; c < kComp; ++c) {
                for (unsigned r = valid > 1 ? valid - 2 : 0; r < valid; ++r) {
                    unsigned par = (p0 + r) & 1u;
                    s.comp[c][par][0] = row_tag(s.id, p0 + r, tokens[r], 100 + c);
                    s.comp[c][par][1] = row_tag(s.id, p0 + r, tokens[r], 200 + c);
                }
                if (valid == 1 && !m.no_anchor) {
                    unsigned par = (p0 + 1) & 1u;
                    s.comp[c][par][0] = anchor[c][0];
                    s.comp[c][par][1] = anchor[c][1];
                }
            }
            acct.comp_commit += uint64_t(kComp) * 4 * kKVDim * 4;
            acct.launches += 1;
        }
        if (valid < fc) {
            if (snap.rollback(s.pages, pool, valid))
                for (unsigned p = (p0 + valid - 1) / kWindow + 1; p <= snap.last; ++p) {
                    s.pages_dev[p] = s.pages[p];
                    acct.page_patch_launches += 1;
                    acct.launches += 1;
                }
            for (int i = 0; i < 3; ++i) s.eng[i] = hist_snap[i];
            for (uint32_t r = 0; r < valid; ++r) eng_hist_step(s.eng, eng_comp(tokens[r]));
        }
        save_predecessor(s, p0, tokens, valid);
    }
    acct.rejected_rows = fc - valid;
    // finalize: token history, position advance, emitted tokens
    for (uint32_t r = 0; r < valid; ++r) {
        if (s.tok.size() <= p0 + r) s.tok.resize(p0 + r + 1, 0);
        s.tok[p0 + r] = tokens[r];
    }
    s.processed = p0 + valid;
    s.emitted += uint32_t(out.emitted.size());
    if (!out.emitted.empty()) s.pending_tok = out.emitted.back();
    return res;
}

// ---- state comparison ----------------------------------------------------
// Physical page ids depend on free-list order, so pages are compared logically:
// the same page indices must be mapped and must hold the same latent content.
static bool self_consistent(const Seq &s, std::string &why) {
    for (unsigned i = 0; i < kPageTableStride; ++i) {
        bool host = s.pages[i] != kNone, dev = s.pages_dev[i] != kNone;
        if (host != dev || (host && s.pages_dev[i] != s.pages[i])) { why = "pages_dev mirror"; return false; }
    }
    return true;
}

static bool same_state(const Seq &a, const Seq &b, const Pool &pa, const Pool &pb, std::string &why) {
    auto chk = [&](bool ok, const char *what) { if (!ok && why.empty()) why = what; return ok; };
    bool ok = true;
    ok &= chk(a.processed == b.processed, "processed");
    ok &= chk(a.pending_tok == b.pending_tok, "pending_tok");
    ok &= chk(a.ring == b.ring, "ring");
    // Latents for pairs at or past the committed frontier are allowed to hold
    // rejected or stale values: nothing may read them (checked by Reader), but
    // they are not part of the committed state.
    for (unsigned i = 0; i < kPageTableStride; ++i) {
        bool ma = a.pages[i] != kNone, mb = b.pages[i] != kNone;
        if (ma != mb) { why = "page_map"; return false; }
        if (!ma) continue;
        for (unsigned r = 0; r < kGroupsPerPage; ++r) {
            uint64_t g = uint64_t(i) * kGroupsPerPage + r;
            if (2 * g + 1 >= a.processed) continue;
            if (pa.content[a.pages[i]][r] != pb.content[b.pages[i]][r]) { why = "page_content"; return false; }
        }
    }
    ok &= chk(std::memcmp(a.comp, b.comp, sizeof a.comp) == 0, "comp");
    ok &= chk(std::memcmp(a.eng, b.eng, sizeof a.eng) == 0, "eng");
    ok &= chk(std::memcmp(a.mtp, b.mtp, sizeof a.mtp) == 0, "mtp");
    ok &= chk(a.prev_x == b.prev_x && a.prev_pos == b.prev_pos && a.prev_valid == b.prev_valid, "prev");
    ok &= chk(std::memcmp(a.prev_topk, b.prev_topk, sizeof a.prev_topk) == 0, "prev_topk");
    ok &= chk(a.tok.size() == b.tok.size(), "tok_size");
    ok &= chk(a.tok == b.tok, "tok");
    return ok;
}

// ---- scenario construction ----------------------------------------------
struct Step {
    std::vector<uint32_t> tokens;   // row tokens, row 0 is the parked token
    std::vector<uint32_t> drafts;   // count-1 drafts
    std::vector<uint32_t> target;   // target prediction per row
    Outcome out;
};

// accept = number of leading drafts the target agrees with; accept == count-1 means
// every draft is accepted and the bonus row is committed too.
static Step make_step(const Seq &s, uint32_t p0, unsigned count, unsigned accept,
                      int eos_at, uint32_t remaining, bool greedy) {
    Step st;
    st.tokens.resize(count);
    st.target.resize(count);
    st.drafts.resize(count ? count - 1 : 0);
    uint32_t tok0 = s.pending_tok ? s.pending_tok : target_fn(s.id, p0, 0);
    st.tokens[0] = tok0;
    st.target[0] = target_fn(s.id, p0, tok0);
    for (unsigned r = 1; r < count; ++r) {
        uint32_t d = (r - 1 < accept) ? st.target[r - 1] : (st.target[r - 1] ^ 1u);
        st.drafts[r - 1] = d;
        st.tokens[r] = d;
        st.target[r] = target_fn(s.id, p0 + r, d);
    }
    uint32_t eos = 0;
    if (eos_at >= 0 && unsigned(eos_at) < count) eos = st.target[eos_at];
    st.out = verify(st.target, st.drafts, count, remaining, eos, greedy);
    return st;
}

static void prime(Seq &s, Pool &pool, uint32_t p0) {
    // Pre-populate a sequence as if positions [0, p0) were committed.
    s.tok.resize(p0);
    for (uint32_t p = 0; p < p0; ++p) s.tok[p] = target_fn(s.id, p, 7);
    for (uint32_t idx = 0; idx <= (p0 ? (p0 - 1) / kWindow : 0); ++idx)
        if (s.pages[idx] == kNone) {
            uint32_t pg = pool.acquire();
            s.pages[idx] = pg;
            s.pages_dev[idx] = pg;
        }
    for (uint32_t p = 0; p < p0; ++p) {
        for (unsigned l = 0; l < kLayers; ++l)
            s.ring[size_t(l) * kWindow + p % kWindow] = row_tag(s.id, p, s.tok[p], l);
        if (p & 1u) {
            uint32_t g = p / 2;
            pool.content[s.pages[g / kGroupsPerPage]][g % kGroupsPerPage] =
                latent_tag(s.id, p - 1, s.tok[p - 1], s.tok[p]);
        }
    }
    for (unsigned c = 0; c < kComp; ++c)
        for (unsigned par = 0; par < 2; ++par) {
            // state slot q holds the last committed row with parity q (k_compress_step)
            uint32_t p = kNone;
            if (p0 >= 1 && par == ((p0 - 1) & 1u)) p = p0 - 1;
            else if (p0 >= 2) p = p0 - 2;
            if (p == kNone) { s.comp[c][par][0] = 0; s.comp[c][par][1] = 0; continue; }
            s.comp[c][par][0] = row_tag(s.id, p, s.tok[p], 100 + c);
            s.comp[c][par][1] = row_tag(s.id, p, s.tok[p], 200 + c);
        }
    for (int i = 0; i < 3; ++i) s.eng[i] = p0 > unsigned(i) ? eng_comp(s.tok[p0 - 1 - i]) : -1;
    s.processed = p0;
    s.pending_tok = p0 ? target_fn(s.id, p0, 3) : 0;
}

struct Case {
    std::string name;
    uint32_t p0;
    unsigned count;
    unsigned accept;
    int eos_at;
    uint32_t max_tokens;   // 0 = unlimited
    bool greedy;
};

struct RunResult {
    bool ok = true;
    bool capacity = false;
    std::string why;
    Acct a, t;
    uint32_t valid = 0;
    std::vector<std::string> errors;
};

static RunResult run_case(const Case &c, const Mutant &m, bool expect_fail = false) {
    RunResult rr;
    Seq base;
    base.init(1, 0);
    Pool pool0;
    prime(base, pool0, c.p0);
    Step st = make_step(base, c.p0, c.count, c.accept, c.eos_at,
                        c.max_tokens ? c.max_tokens - base.emitted : UINT32_MAX, c.greedy);
    rr.valid = st.out.valid;

    Seq sa = base, stt = base, sc = base;
    Pool pa = pool0, pt = pool0, pc = pool0;
    std::vector<Tag> journal(size_t(kLayers) * kSpecBatchRows, 0);
    auto ra = run_step(Backend::Reference, sa, pa, c.p0, st.tokens, c.count, st.out, 0, &journal, nullptr, m);
    auto rt = run_step(Backend::Transactional, stt, pt, c.p0, st.tokens, c.count, st.out, 0, nullptr, nullptr, m);
    auto rc = run_step(Backend::Oracle, sc, pc, c.p0, st.tokens, c.count, st.out, 0, nullptr, nullptr, m);
    if (!ra.errors.empty() && ra.errors[0].rfind("capacity", 0) == 0) {
        // Protocol rejection: the engine returns E_CAPACITY and must not mutate state.
        std::string w1, w2;
        bool same1 = same_state(sa, base, pa, pool0, w1), same2 = same_state(stt, base, pt, pool0, w2);
        rr.ok = same1 && same2 && !rt.errors.empty();
        rr.why = rr.ok ? "capacity-rejected, state unchanged" : "capacity path mutated state";
        rr.capacity = true;
        return rr;
    }
    rr.a = ra.acct;
    rr.t = rt.acct;
    for (auto &e : ra.errors) rr.errors.push_back("A: " + e);
    for (auto &e : rt.errors) rr.errors.push_back("T: " + e);
    for (auto &e : rc.errors) rr.errors.push_back("C: " + e);
    std::string why;
    if (!same_state(sa, sc, pa, pc, why)) { rr.ok = false; rr.why = "A!=C " + why; }
    std::string why2;
    if (!same_state(stt, sc, pt, pc, why2)) { rr.ok = false; rr.why += (rr.why.empty() ? "" : " ") + std::string("T!=C ") + why2; }
    std::string why3;
    if (!self_consistent(sa, why3) || !self_consistent(stt, why3)) { rr.ok = false; rr.why += " devmirror"; }
    if (!rr.errors.empty()) { rr.ok = false; rr.why += " readcheck"; }
    // pool conservation: every mapped page must be referenced exactly once per sequence
    unsigned mapped = 0, refs = 0;
    for (uint32_t pg : sa.pages) if (pg != kNone) { ++mapped; if (pa.ref[pg] < 1) { rr.ok = false; rr.why += " pageleak"; } }
    for (int r : pa.ref) refs += unsigned(r);
    if (mapped != refs) { rr.ok = false; rr.why += " refcount"; }
    (void)expect_fail;
    return rr;
}

// ---- isolation: two sequences sharing one step journal ------------------
static bool run_multi(unsigned ca, unsigned aa, uint32_t p0a, unsigned cb, unsigned ab, uint32_t p0b,
                      std::string &why) {
    Seq b1, b2;
    b1.init(11, 0);
    b2.init(12, 1);
    Pool pool0;
    prime(b1, pool0, p0a);
    prime(b2, pool0, p0b);
    Step s1 = make_step(b1, p0a, ca, aa, -1, UINT32_MAX, true);
    Step s2 = make_step(b2, p0b, cb, ab, -1, UINT32_MAX, true);
    if (ca + cb > kSpecBatchRows) { why = "batch exceeds kSpecBatchRows"; return false; }

    Seq a1 = b1, a2 = b2, t1 = b1, t2 = b2, c1 = b1, c2 = b2;
    Pool pa = pool0, pt = pool0, pc = pool0;
    std::vector<Tag> journal(size_t(kLayers) * kSpecBatchRows, 0);
    std::vector<Tag> commit(size_t(kLayers) * kSpecBatchRows, 0);
    Mutant m;
    auto r1 = run_step(Backend::Reference, a1, pa, p0a, s1.tokens, ca, s1.out, 0, &journal, nullptr, m);
    auto r2 = run_step(Backend::Reference, a2, pa, p0b, s2.tokens, cb, s2.out, ca, &journal, nullptr, m);
    auto r3 = run_step(Backend::Transactional, t1, pt, p0a, s1.tokens, ca, s1.out, 0, nullptr, &commit, m);
    auto r4 = run_step(Backend::Transactional, t2, pt, p0b, s2.tokens, cb, s2.out, ca, nullptr, &commit, m);
    auto r5 = run_step(Backend::Oracle, c1, pc, p0a, s1.tokens, ca, s1.out, 0, nullptr, nullptr, m);
    auto r6 = run_step(Backend::Oracle, c2, pc, p0b, s2.tokens, cb, s2.out, ca, nullptr, nullptr, m);
    if (!r1.errors.empty() || !r2.errors.empty() || !r3.errors.empty() || !r4.errors.empty() ||
        !r5.errors.empty() || !r6.errors.empty()) { why = "read check failed in multi batch"; return false; }
    std::string w;
    if (!same_state(a1, c1, pa, pc, w)) { why = "seq1 A!=C " + w; return false; }
    if (!same_state(a2, c2, pa, pc, w)) { why = "seq2 A!=C " + w; return false; }
    if (!same_state(t1, c1, pt, pc, w)) { why = "seq1 T!=C " + w; return false; }
    if (!same_state(t2, c2, pt, pc, w)) { why = "seq2 T!=C " + w; return false; }
    // no page may be referenced by both sequences, and none may be leaked
    for (unsigned i = 0; i < kPageTableStride; ++i) {
        uint32_t x = a1.pages[i], y = a2.pages[i];
        if (x != kNone && y != kNone && x == y) { why = "page shared between sequences"; return false; }
    }
    unsigned mapped = 0;
    for (unsigned i = 0; i < kPageTableStride; ++i) mapped += (a1.pages[i] != kNone) + (a2.pages[i] != kNone);
    unsigned refs = 0;
    for (int r : pa.ref) refs += unsigned(r);
    if (mapped != refs) { why = "page refcount leak"; return false; }
    if (!self_consistent(a1, w) || !self_consistent(a2, w)) { why = "device page table mirror"; return false; }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    bool quiet = argc > 1 && std::string(argv[1]) == "--quiet";
    std::vector<Case> cases;
    auto add = [&](const char *n, uint32_t p0, unsigned count, unsigned accept, int eos_at = -1,
                   uint32_t max_tokens = 0, bool greedy = true) {
        cases.push_back({n, p0, count, accept, eos_at, max_tokens, greedy});
    };
    // accepted counts 0..K at K=3
    for (unsigned a = 0; a <= 3; ++a) add("k3_accept", 300, 4, a);
    // full accepted sweep at several K, both sampler modes
    for (unsigned count : {2u, 3u, 5u, 8u, 64u, 127u, 128u, 129u, 255u, 256u, 257u, 513u})
        for (unsigned a = 0; a < count; a += (count > 16 ? (count / 8 ? count / 8 : 1) : 1))
            add("sweep", 1000 + count, count, a);
    // window and page boundaries, shift, hostile wraparound
    for (uint32_t p0 : {0u, 1u, 126u, 127u, 128u, 129u, 255u, 256u, 257u, 383u, 384u, 385u})
        for (unsigned count : {2u, 4u, 129u, 513u})
            for (unsigned a : {0u, 1u, count > 2 ? count - 2 : 0u, count - 1})
                if (a < count) add("boundary", p0, count, a);
    // terminal: EOS on an accepted row, and max_tokens truncation
    for (unsigned a : {1u, 2u, 3u}) add("eos", 500, 4, a, int(a));
    for (uint32_t mt : {1u, 2u, 3u}) add("maxtok", 500, 4, 3, -1, mt);
    add("eos_first", 500, 4, 3, 0);
    // context ceiling
    add("ctx_last", kCtxMax - 4, 4, 1);
    add("ctx_overflow", kCtxMax - 3, 4, 1);
    // sampled mode
    for (unsigned a = 0; a <= 3; ++a) add("sampled", 700, 4, a, -1, 0, false);

    Acct aggA, aggT;
    unsigned fails = 0, total = 0;
    for (auto &c : cases) {
        RunResult r = run_case(c, Mutant{});
        ++total;
        if (!r.ok) {
            ++fails;
            std::printf("FAIL %-12s p0=%-8u count=%-4u accept=%-4u valid=%-4u %s\n", c.name.c_str(),
                        c.p0, c.count, c.accept, r.valid, r.why.c_str());
            for (auto &e : r.errors) std::printf("      %s\n", e.c_str());
        } else if (!quiet && c.count <= 8) {
            std::printf("ok   %-12s p0=%-8u count=%-4u accept=%-4u valid=%-4u A=%lluB T=%lluB A_launch=%llu T_launch=%llu replay_rows=%llu\n",
                        c.name.c_str(), c.p0, c.count, c.accept, r.valid,
                        (unsigned long long)r.a.total(), (unsigned long long)r.t.total(),
                        (unsigned long long)r.a.launches, (unsigned long long)r.t.launches,
                        (unsigned long long)r.a.comp_replay_rows);
        }
        if (!r.capacity) { aggA.add(r.a); aggT.add(r.t); }
    }
    std::printf("\ncases=%u fails=%u (capacity-rejected cases are checked for state immutability)\n",
                total, fails);
    std::printf("A bytes=%llu ring=%llu journal=%llu restore=%llu comp_save=%llu snap=%llu comp_restore=%llu launches=%llu replay_rows=%llu\n",
                (unsigned long long)aggA.total(), (unsigned long long)aggA.ring_write,
                (unsigned long long)aggA.journal_write,
                (unsigned long long)(aggA.restore_read + aggA.restore_write),
                (unsigned long long)aggA.comp_save,
                (unsigned long long)aggA.comp_snapshot, (unsigned long long)aggA.comp_restore,
                (unsigned long long)aggA.launches, (unsigned long long)aggA.comp_replay_rows);
    std::printf("T bytes=%llu retain=%llu commit=%llu comp_save=%llu anchor=%llu comp_commit=%llu launches=%llu replay_rows=%llu\n",
                (unsigned long long)aggT.total(), (unsigned long long)aggT.retain_write,
                (unsigned long long)(aggT.commit_read + aggT.commit_write),
                (unsigned long long)aggT.comp_save,
                (unsigned long long)aggT.comp_anchor, (unsigned long long)aggT.comp_commit,
                (unsigned long long)aggT.launches, (unsigned long long)aggT.comp_replay_rows);

    // ---- multi path: ring write covers only the last kWindow rows -------
    g_tail_only = true;
    unsigned tail_fails = 0;
    for (auto &c : cases) {
        RunResult r = run_case(c, Mutant{});
        if (!r.ok && !r.capacity) { ++tail_fails;
            std::printf("FAIL(tail) %-12s p0=%u count=%u accept=%u %s\n", c.name.c_str(), c.p0, c.count,
                        c.accept, r.why.c_str()); }
    }
    g_tail_only = false;
    std::printf("tail-only ring write variant: cases=%zu fails=%u\n", cases.size(), tail_fails);

    // ---- isolation: two sequences in one batch --------------------------
    unsigned multi_fails = 0, multi_total = 0;
    for (unsigned ca : {2u, 4u, 129u, 300u})
        for (unsigned cb : {2u, 4u, 129u, 256u}) {
            if (ca + cb > kSpecBatchRows) continue;
            for (unsigned aa : {0u, 1u, ca - 1})
                for (unsigned ab : {0u, cb - 1}) {
                    std::string why;
                    ++multi_total;
                    if (!run_multi(ca, aa, 700, cb, ab, 900, why)) {
                        ++multi_fails;
                        if (multi_fails < 5)
                            std::printf("FAIL(multi) ca=%u aa=%u cb=%u ab=%u %s\n", ca, aa, cb, ab, why.c_str());
                    }
                }
        }
    std::printf("multi-sequence isolation: cases=%u fails=%u\n", multi_total, multi_fails);

    // ---- controls: mutants must be caught -------------------------------
    struct M { const char *name; Mutant m; };
    std::vector<M> mutants = {
        {"T_no_anchor", Mutant{true, false, false, false}},
        {"A_restore_off_by_one", Mutant{false, true, false, false}},
        {"T_commit_extra_row", Mutant{false, false, true, false}},
        {"T_commit_reverse", Mutant{false, false, false, true}},
    };
    std::printf("\n-- controls --\n");
    for (auto &mu : mutants) {
        unsigned caught = 0, ran = 0;
        std::string first;
        for (auto &c : cases) {
            RunResult r = run_case(c, mu.m);
            ++ran;
            if (!r.ok) { ++caught; if (first.empty()) first = c.name + " p0=" + std::to_string(c.p0) +
                                                     " count=" + std::to_string(c.count) +
                                                     " accept=" + std::to_string(c.accept); }
        }
        std::printf("%-22s caught=%u/%u first=%s\n", mu.name, caught, ran, first.c_str());
    }
    return (fails || tail_fails || multi_fails) ? 1 : 0;
}
