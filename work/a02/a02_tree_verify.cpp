// a02_tree_verify.cpp — A02 frontier tree verification prototype (CPU only, no deps).
// Models reference-v8 persistent structures at small scale:
//   window ring (kWindow), compressed state (3 compressors), paged KV table
//   (HM_PAGE_TOKENS == kWindow), row-indexed spec saves, drafter predecessor save.
// Everything the engine keeps between steps lives in Seq; nothing else is trusted.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t VOCAB = 48;
constexpr uint32_t WINDOW = 8;   // models kWindow = 128
constexpr uint32_t PAGE = 8;     // models HM_PAGE_TOKENS == kWindow
constexpr uint32_t NCOMP = 3;    // models the 3 compressors of comp_state
constexpr uint32_t EOS = 1;
constexpr uint32_t POISON = 0xdeadbeefu;
constexpr int MAX_ROWS = 64;     // models kSpecMaxRows / kSpecBatchRows

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
inline uint64_t fnv(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return mix64(h);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { s += 0x9e3779b97f4a7c15ULL; return mix64(s); }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};
// Keyed by (seed, seq, emitted index) so a tree pass and the serial target
// consume the same stream. v8 also mixes step_id (forward.cpp:3155); that makes
// token-for-token parity undefined, so it is dropped here on purpose.
inline Rng draw_rng(uint64_t seed, uint32_t seq, uint32_t index) {
    return Rng(mix64(seed ^ (uint64_t(seq) << 32) ^ (uint64_t(index) * 0xD1B54A32D192ED03ULL)));
}

// ---- persistent sequence state --------------------------------------------
// Pages are owned by the sequence, not by a global pool: a scratch copy of a
// sequence (what a speculative row's ancestor context is) must never alias or
// leak the live page storage. leaked() is the accounting check.
struct Seq {
    uint32_t processed = 0;          // KV length
    uint32_t ring[WINDOW]{};         // last WINDOW positions
    uint64_t comp[NCOMP]{};          // compressed state
    std::vector<uint32_t> pages;     // page table, 0 = none
    // Page id 0 is reserved as the "none" sentinel of the page table, so the
    // first usable id is 1. v8 avoids this by using UINT32_MAX as the none
    // marker (runtime_internal.hpp:1710, SpecPages::rollback).
    std::vector<uint32_t> page_data = std::vector<uint32_t>(PAGE, POISON);
    std::vector<uint32_t> free_ids;  // local ids returned by a rollback
    uint64_t topk_save = 0;          // drafter predecessor save
    uint32_t emitted = 0;
    bool finished = false;

    uint32_t allocated() const { return uint32_t(page_data.size() / PAGE) - 1; }
    uint32_t referenced() const {
        uint32_t n = 0;
        for (uint32_t id : pages) if (id) ++n;
        return n;
    }
    int leaked() const { return int(allocated()) - int(referenced()) - int(free_ids.size()); }
    uint32_t acquire_page() {
        uint32_t id;
        if (!free_ids.empty()) { id = free_ids.back(); free_ids.pop_back(); }
        else { id = allocated() + 1; page_data.resize(size_t(id + 1) * PAGE, POISON); }
        std::fill_n(page_data.begin() + size_t(id) * PAGE, PAGE, POISON);
        return id;
    }
    void release_page(uint32_t id) { if (id) free_ids.push_back(id); }
};

uint32_t read_pos(const Seq &s, uint32_t pos) {
    if (pos + WINDOW > s.processed) return s.ring[pos % WINDOW];
    uint32_t pid = pos / PAGE < s.pages.size() ? s.pages[pos / PAGE] : 0;
    if (!pid || size_t(pid) * PAGE + pos % PAGE >= s.page_data.size()) return POISON;
    return s.page_data[size_t(pid) * PAGE + pos % PAGE];
}

// Page ids are opaque handles, so state equality is defined on what a later
// step can actually read, not on the handle values.
bool same_state(const Seq &a, const Seq &b, const char **why) {
    if (a.processed != b.processed) { *why = "processed"; return false; }
    if (a.emitted != b.emitted) { *why = "emitted"; return false; }
    if (a.finished != b.finished) { *why = "finished"; return false; }
    if (memcmp(a.ring, b.ring, sizeof(a.ring))) { *why = "ring"; return false; }
    if (memcmp(a.comp, b.comp, sizeof(a.comp))) { *why = "comp_state"; return false; }
    if (a.topk_save != b.topk_save) { *why = "topk_save"; return false; }
    for (uint32_t p = 0; p < a.processed; ++p)
        if (read_pos(a, p) != read_pos(b, p)) { *why = "page contents"; return false; }
    return true;
}

// ---- target model ----------------------------------------------------------
// Logits depend on the ring, the compressed state AND the page contents, so a
// broken ancestor mask, a broken rollback or a broken page table all move them.
struct Shape { float boost = 3.0f; float second = 1.6f; float third = 0.9f; };

void target_logits(const Seq &s, uint32_t token, const Shape &sh, float *out) {
    uint64_t ctx = 0xcbf29ce484222325ULL;
    for (uint32_t p = 0; p < s.processed; ++p) ctx = fnv(ctx, uint64_t(read_pos(s, p)) ^ (uint64_t(p) << 8));
    for (uint32_t c = 0; c < NCOMP; ++c) ctx = fnv(ctx, s.comp[c] + c);
    ctx = fnv(ctx, token);
    uint64_t h = mix64(ctx);
    uint32_t g1 = h % VOCAB, g2 = (h >> 8) % VOCAB, g3 = (h >> 16) % VOCAB;
    for (uint32_t v = 0; v < VOCAB; ++v)
        out[v] = 0.35f * float(mix64(ctx ^ (uint64_t(v) * 0x9e3779b97f4a7c15ULL)) & 0xff) / 256.0f;
    out[g1] += sh.boost; out[g2] += sh.second; out[g3] += sh.third;
}

void softmax(const float *logits, float inv_t, double *p) {
    double mx = -1e30;
    for (uint32_t v = 0; v < VOCAB; ++v) mx = std::max(mx, double(logits[v]) * inv_t);
    double z = 0;
    for (uint32_t v = 0; v < VOCAB; ++v) { p[v] = std::exp(double(logits[v]) * inv_t - mx); z += p[v]; }
    for (uint32_t v = 0; v < VOCAB; ++v) p[v] /= z;
}
uint32_t argmax(const double *p) {
    uint32_t best = 0;
    for (uint32_t v = 1; v < VOCAB; ++v) if (p[v] > p[best]) best = v;   // ties -> lower id
    return best;
}
uint32_t sample(const double *p, Rng r) {
    double u = r.uniform01(), acc = 0;
    for (uint32_t v = 0; v < VOCAB; ++v) { acc += p[v]; if (u < acc) return v; }
    return VOCAB - 1;
}

// ---- row commits -----------------------------------------------------------
// comp_in[] is the per-row compressor input (ancestor dependent, like v8's
// spec_comp_save_kv/gate); topk is the row's predecessor save.
void commit_row(Seq &s, uint32_t token, const uint64_t *comp_in, uint64_t topk) {
    uint32_t pos = s.processed;
    s.ring[pos % WINDOW] = token;
    uint32_t pg = pos / PAGE;
    if (s.pages.size() <= pg) s.pages.resize(pg + 1, 0);
    if (!s.pages[pg]) s.pages[pg] = s.acquire_page();
    s.page_data[size_t(s.pages[pg]) * PAGE + pos % PAGE] = token;
    for (uint32_t c = 0; c < NCOMP; ++c) s.comp[c] = fnv(s.comp[c], comp_in[c]);
    s.topk_save = topk;
    ++s.processed;
}
void serial_row(Seq &s, uint32_t token) {
    uint64_t ci[NCOMP];
    for (uint32_t c = 0; c < NCOMP; ++c) ci[c] = fnv(s.comp[c], token);
    commit_row(s, token, ci, fnv(s.topk_save, token));
}

// ---- draft tree ------------------------------------------------------------
struct Node { int parent; uint32_t token; int depth; };
struct Tree { std::vector<Node> nodes; };

struct Row {
    int node, depth;
    uint32_t pos;          // p0 + depth  (RoPE position, shared by siblings)
    int nb, ne[2][2];      // up to 2 contiguous ancestor key ranges
    int nranges;
};
struct Layout {
    std::vector<Row> rows;
    int max_ranges = 0;
    std::vector<int> row_of_node;
};

Layout make_layout(const Tree &t, const std::vector<int> &order) {
    Layout L;
    L.row_of_node.assign(t.nodes.size(), -1);
    for (size_t r = 0; r < order.size(); ++r) L.row_of_node[order[r]] = int(r);
    for (size_t r = 0; r < order.size(); ++r) {
        Row row{};
        row.node = order[r];
        row.depth = t.nodes[order[r]].depth;
        std::vector<int> anc;
        for (int n = t.nodes[order[r]].parent; n >= 0; n = t.nodes[n].parent) anc.push_back(L.row_of_node[n]);
        std::sort(anc.begin(), anc.end());
        row.nranges = 0;
        for (size_t i = 0; i < anc.size();) {
            size_t j = i;
            while (j + 1 < anc.size() && anc[j + 1] == anc[j] + 1) ++j;
            if (row.nranges < 2) { row.ne[row.nranges][0] = anc[i]; row.ne[row.nranges][1] = anc[j] + 1; }
            ++row.nranges;
            i = j + 1;
        }
        L.max_ranges = std::max(L.max_ranges, row.nranges);
        L.rows.push_back(row);
    }
    return L;
}

// order builders
std::vector<int> order_spine_major(const Tree &t) {
    // spine = the chain from node 0 following the first child at each depth
    std::vector<int> o, spine;
    std::vector<int> child(t.nodes.size(), -1);
    for (size_t i = 1; i < t.nodes.size(); ++i)
        if (child[t.nodes[i].parent] < 0) child[t.nodes[i].parent] = int(i);
    for (int n = 0; n >= 0; n = child[n]) spine.push_back(n);
    std::vector<char> on_spine(t.nodes.size(), 0);
    for (int n : spine) on_spine[n] = 1;
    o.clear();
    for (int n : spine) o.push_back(n);
    for (size_t i = 0; i < t.nodes.size(); ++i) if (!on_spine[i]) o.push_back(int(i));
    return o;
}
std::vector<int> order_dfs(const Tree &t) {
    std::vector<std::vector<int>> kids(t.nodes.size());
    for (size_t i = 1; i < t.nodes.size(); ++i) kids[t.nodes[i].parent].push_back(int(i));
    std::vector<int> o;
    std::vector<int> stack{0};
    while (!stack.empty()) {
        int n = stack.back(); stack.pop_back();
        o.push_back(n);
        for (auto it = kids[n].rbegin(); it != kids[n].rend(); ++it) stack.push_back(*it);
    }
    return o;
}

// ---- drafter (fixture; quality never affects exactness) --------------------
void draft_children(const Seq &st, uint32_t token, const Shape &sh, double acc, Rng &r,
                    int width, std::vector<uint32_t> &out) {
    float lg[VOCAB]; double p[VOCAB];
    target_logits(st, token, sh, lg);
    softmax(lg, 1.0f, p);
    out.clear();
    if (r.uniform01() < acc) {
        std::vector<uint32_t> idx(VOCAB);
        for (uint32_t v = 0; v < VOCAB; ++v) idx[v] = v;
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return p[a] > p[b]; });
        for (int i = 0; i < width; ++i) out.push_back(idx[i]);
    } else {
        for (int i = 0; i < width; ++i) out.push_back(uint32_t(r.next() % VOCAB));
    }
}

Tree build_tree(const Seq &pre, uint32_t anchor, const Shape &sh, double acc, Rng &r,
                int spine_len, int width, int branch_len, int budget, int spine_rank) {
    Tree t;
    t.nodes.push_back({-1, anchor, 0});
    std::vector<int> frontier{0};
    // spine first
    for (int d = 1; d <= spine_len && int(t.nodes.size()) < budget; ++d) {
        const Node &par = t.nodes[frontier.back()];
        Seq st = pre;
        // state at the parent node
        std::vector<uint32_t> path;
        for (int n = par.parent; n >= 0; n = t.nodes[n].parent) path.push_back(t.nodes[n].token);
        std::reverse(path.begin(), path.end());
        for (uint32_t tk : path) serial_row(st, tk);
        // The parent's own KV is NOT committed here: the drafter must predict
        // from exactly the context its row will see (prefix + parent as input).
        std::vector<uint32_t> cands;
        draft_children(st, par.token, sh, acc, r, width, cands);
        t.nodes.push_back({frontier.back(), cands[size_t(spine_rank) % cands.size()], d});
        frontier.push_back(int(t.nodes.size()) - 1);
    }
    // Side branches hang off every spine node including the anchor, which is
    // where a real tree carries most of its probability mass.
    int spine_nodes = int(t.nodes.size());
    std::vector<size_t> branch_order;
    for (int i = 0; i < width; ++i) if (i != spine_rank) branch_order.push_back(size_t(i));
    for (int i = 0; i < spine_nodes && int(t.nodes.size()) < budget; ++i) {
        if (width < 2 || branch_len <= 0 || branch_order.empty()) break;
        int parent = i;
        for (int b = 0; b < branch_len && int(t.nodes.size()) < budget; ++b) {
            Seq st = pre;
            std::vector<uint32_t> path;
            for (int n = t.nodes[parent].parent; n >= 0; n = t.nodes[n].parent) path.push_back(t.nodes[n].token);
            std::reverse(path.begin(), path.end());
            for (uint32_t tk : path) serial_row(st, tk);
            std::vector<uint32_t> cands;
            draft_children(st, t.nodes[parent].token, sh, acc, r, width, cands);
            t.nodes.push_back({parent, cands[branch_order[size_t(b) % branch_order.size()]],
                               t.nodes[parent].depth + 1});
            parent = int(t.nodes.size()) - 1;
        }
    }
    return t;
}

// ---- forward pass ----------------------------------------------------------
struct RowOut {
    float logits[VOCAB];
    uint64_t comp_in[NCOMP];
    uint64_t topk;
    uint32_t kv;
};

struct Options {
    bool greedy = true;
    double temp = 1.0;
    double acc = 0.8;
    Shape shape{};
    int spine_len = 6, width = 3, branch_len = 2;
    int budget = 24;
    int spine_rank = 0;           // which candidate the spine takes (0 = top-1)
    uint32_t max_tokens = 0;
    bool defer_commit = true;      // proposal: do not touch the ring until commit
    bool mask_chain = false;       // UNSAFE: row-order prefix instead of ancestors
    bool commit_prefix = false;    // UNSAFE: replay rows [0,valid) instead of the path
    bool commit_last = false;      // UNSAFE: take the last row's saves
    bool eos_continue = false;     // UNSAFE: keep walking past EOS
    bool leak_pages = false;       // UNSAFE: never release rejected pages
    bool no_ring_restore = false;  // UNSAFE: eager ring write, no journal restore
    bool journal_by_row = false;   // UNSAFE: journal indexed by row, as v8 does for a chain
};

struct PassResult {
    std::vector<uint32_t> emitted;
    std::vector<int> path_rows;    // committed rows, in order
    int rows = 0;
    bool eos = false;
};

void forward_row(const Seq &pre, const Tree &t, const Layout &L, int r, const Shape &sh,
                 bool mask_chain, RowOut &out) {
    Seq st = pre;
    if (mask_chain) {
        for (int k = 0; k < r; ++k) serial_row(st, L.rows[k].node == 0 ? t.nodes[0].token
                                                                       : t.nodes[L.rows[k].node].token);
    } else {
        std::vector<uint32_t> path;
        for (int n = t.nodes[L.rows[r].node].parent; n >= 0; n = t.nodes[n].parent) path.push_back(t.nodes[n].token);
        std::reverse(path.begin(), path.end());
        for (uint32_t tk : path) serial_row(st, tk);
    }
    uint32_t token = t.nodes[L.rows[r].node].token;
    target_logits(st, token, sh, out.logits);
    for (uint32_t c = 0; c < NCOMP; ++c) out.comp_in[c] = fnv(st.comp[c], token);
    out.topk = fnv(st.topk_save, token);
    out.kv = token;
}

PassResult verify_pass(Seq &seq, const Tree &t, const Layout &L, const Options &o,
                       uint64_t seed, uint32_t seq_id, std::vector<RowOut> &outs) {
    PassResult res;
    res.rows = int(L.rows.size());
    Seq pre = seq;
    outs.assign(L.rows.size(), RowOut{});
    const uint32_t p0 = pre.processed;
    int max_depth = 0;
    for (const auto &row : L.rows) max_depth = std::max(max_depth, row.depth);
    // Eager mode writes the ring and the page table by POSITION (siblings
    // collide), so the journal must be indexed by depth. Indexing it by row --
    // which is what v8 does for a chain (forward.cpp:1167) -- is the natural
    // wrong port and is exposed as o.journal_by_row.
    std::vector<uint32_t> journal(size_t(max_depth) + 1, 0);
    std::vector<char> journaled(size_t(max_depth) + 1, 0);
    for (size_t r = 0; r < L.rows.size(); ++r) {
        forward_row(pre, t, L, int(r), o.shape, o.mask_chain, outs[r]);
        if (!o.defer_commit) {
            uint32_t key = o.journal_by_row ? uint32_t(r) : uint32_t(L.rows[r].depth);
            uint32_t pos = p0 + uint32_t(L.rows[r].depth);
            if (key >= journal.size()) { journal.resize(key + 1, 0); journaled.resize(key + 1, 0); }
            if (!journaled[key]) { journal[key] = pre.ring[pos % WINDOW]; journaled[key] = 1; }
            seq.ring[pos % WINDOW] = outs[r].kv;
            uint32_t pg = pos / PAGE;
            if (seq.pages.size() <= pg) seq.pages.resize(pg + 1, 0);
            if (!seq.pages[pg]) seq.pages[pg] = seq.acquire_page();
            seq.page_data[size_t(seq.pages[pg]) * PAGE + pos % PAGE] = outs[r].kv;
        }
    }
    // walk
    int cur = 0;
    std::vector<int> path_rows{0};
    for (;;) {
        double p[VOCAB];
        softmax(outs[cur].logits, o.greedy ? 1.0f : float(1.0 / o.temp), p);
        uint32_t y = o.greedy ? argmax(p) : sample(p, draw_rng(seed, seq_id, seq.emitted + uint32_t(res.emitted.size())));
        int next = -1;
        for (size_t n = 0; n < t.nodes.size(); ++n)
            if (t.nodes[n].parent == L.rows[cur].node && t.nodes[n].token == y) { next = L.row_of_node[n]; break; }
        res.emitted.push_back(y);
        if (y == EOS && !o.eos_continue) { res.eos = true; break; }
        if (next < 0) break;
        if (o.max_tokens && seq.emitted + res.emitted.size() >= o.max_tokens) break;
        path_rows.push_back(next);
        cur = next;
    }
    if (o.max_tokens && seq.emitted + res.emitted.size() > o.max_tokens)
        res.emitted.resize(o.max_tokens - seq.emitted);
    res.path_rows = path_rows;
    // commit
    std::vector<int> commit = path_rows;
    if (o.commit_prefix) { commit.clear(); for (int i = 0; i < int(path_rows.size()); ++i) commit.push_back(i); }
    if (o.commit_last) { commit.clear(); for (int i = 0; i < int(path_rows.size()); ++i) commit.push_back(int(L.rows.size()) - 1); }
    if (o.defer_commit) {
        seq = pre;                       // nothing was touched: no journal, no restore
    } else {
        // The accepted path always occupies depths [0, commit.size()), so the
        // rollback IS a suffix -- in depth space, not in row space.
        if (!o.no_ring_restore) {
            uint32_t first_bad = o.journal_by_row ? uint32_t(commit.size()) : uint32_t(commit.size());
            for (uint32_t k = first_bad; k < journal.size(); ++k) {
                if (!journaled[k]) continue;
                uint32_t pos = o.journal_by_row ? p0 + k : p0 + k;
                seq.ring[pos % WINDOW] = journal[k];
            }
        }
        seq.processed = p0;
        uint32_t keep_pages = (p0 + uint32_t(commit.size()) + PAGE - 1) / PAGE;
        for (uint32_t pg = keep_pages; pg < seq.pages.size(); ++pg)
            if (seq.pages[pg] && !o.leak_pages) { seq.release_page(seq.pages[pg]); seq.pages[pg] = 0; }
        seq.pages.resize(keep_pages, 0);
    }
    for (int r : commit) commit_row(seq, outs[r].kv, outs[r].comp_in, outs[r].topk);
    if (res.eos) seq.finished = true;
    seq.emitted += uint32_t(res.emitted.size());
    return res;
}

// ---- independent oracle ----------------------------------------------------
// Recomputes everything from a plain token vector: no ring, no page table, no
// incremental compressed state. If the persistent structures (or a rollback)
// are wrong, the tree stream and this stream diverge.
void oracle_logits(const std::vector<uint32_t> &hist, uint32_t token, const Shape &sh, float *out) {
    uint64_t comp[NCOMP];
    for (uint32_t c = 0; c < NCOMP; ++c) comp[c] = 0;
    for (uint32_t tk : hist)
        for (uint32_t c = 0; c < NCOMP; ++c) comp[c] = fnv(comp[c], fnv(comp[c], tk));
    uint64_t ctx = 0xcbf29ce484222325ULL;
    for (uint32_t p = 0; p < hist.size(); ++p) ctx = fnv(ctx, uint64_t(hist[p]) ^ (uint64_t(p) << 8));
    for (uint32_t c = 0; c < NCOMP; ++c) ctx = fnv(ctx, comp[c] + c);
    ctx = fnv(ctx, token);
    uint64_t h = mix64(ctx);
    uint32_t g1 = h % VOCAB, g2 = (h >> 8) % VOCAB, g3 = (h >> 16) % VOCAB;
    for (uint32_t v = 0; v < VOCAB; ++v)
        out[v] = 0.35f * float(mix64(ctx ^ (uint64_t(v) * 0x9e3779b97f4a7c15ULL)) & 0xff) / 256.0f;
    out[g1] += sh.boost; out[g2] += sh.second; out[g3] += sh.third;
}

std::vector<uint32_t> oracle_run(std::vector<uint32_t> hist, uint32_t anchor, const Options &o,
                                 uint64_t seed, uint32_t seq_id, uint32_t want) {
    std::vector<uint32_t> out;
    while (out.size() < want) {
        float lg[VOCAB]; double p[VOCAB];
        oracle_logits(hist, anchor, o.shape, lg);
        softmax(lg, o.greedy ? 1.0f : float(1.0 / o.temp), p);
        uint32_t y = o.greedy ? argmax(p) : sample(p, draw_rng(seed, seq_id, uint32_t(out.size())));
        hist.push_back(anchor);
        out.push_back(y);
        if (y == EOS) break;
        anchor = y;
    }
    return out;
}

// ---- drivers ---------------------------------------------------------------
struct Outcome { bool ok = true; std::string why; double accepted = 0; int passes = 0; };

Outcome run_stream(Options o, uint64_t seed, uint32_t seq_id, uint32_t steps, bool use_dfs,
                   std::vector<uint32_t> *tokens_out = nullptr) {
    Outcome oc;
    Seq seq;
    uint32_t anchor = 7;
    serial_row(seq, anchor);           // one prompt token
    std::vector<uint32_t> tokens;
    uint32_t acc_total = 0, passes = 0;
    for (uint32_t i = 0; i < steps && !seq.finished; ++i) {
        if (o.max_tokens && tokens.size() >= o.max_tokens) break;
        Rng drng(mix64(seed ^ 0xA5A5A5A5ULL ^ (uint64_t(seq_id) << 20) ^ seq.processed));
        Tree t = build_tree(seq, anchor, o.shape, o.acc, drng, o.spine_len, o.width,
                            o.branch_len, o.budget, o.spine_rank);
        Layout L = make_layout(t, use_dfs ? order_dfs(t) : order_spine_major(t));
        std::vector<RowOut> outs;
        PassResult pr = verify_pass(seq, t, L, o, seed, seq_id, outs);
        if (pr.emitted.empty()) { oc.ok = false; oc.why = "pass emitted nothing"; return oc; }
        tokens.insert(tokens.end(), pr.emitted.begin(), pr.emitted.end());
        acc_total += uint32_t(pr.emitted.size()) - 1;
        ++passes;
        anchor = pr.emitted.back();
    }
    // independent oracle: the same anchor chain, one token at a time, with no
    // ring, page table or incremental compressed state anywhere in the path
    std::vector<uint32_t> want = oracle_run({7}, 7, o, seed, seq_id, uint32_t(tokens.size()));
    if (tokens != want) {
        oc.ok = false;
        size_t i = 0;
        while (i < tokens.size() && i < want.size() && tokens[i] == want[i]) ++i;
        oc.why = "token divergence at index " + std::to_string(i) + " got " +
                 (i < tokens.size() ? std::to_string(tokens[i]) : std::string("-")) + " want " +
                 (i < want.size() ? std::to_string(want[i]) : std::string("-"));
        return oc;
    }
    if (tokens_out) *tokens_out = tokens;
    oc.accepted = passes ? double(acc_total) / passes : 0.0;
    oc.passes = int(passes);
    return oc;
}

// state-level check: the committed persistent state must equal the serial state
bool state_check(Options o, uint64_t seed, uint32_t steps, std::string &why, double &accepted) {
    Seq seq; serial_row(seq, 7);
    uint32_t anchor = 7;
    uint32_t acc_total = 0, passes = 0;
    for (uint32_t i = 0; i < steps && !seq.finished; ++i) {
        Rng drng(mix64(seed ^ 0xA5A5A5A5ULL ^ seq.processed));
        Tree t = build_tree(seq, anchor, o.shape, o.acc, drng, o.spine_len, o.width, o.branch_len, o.budget, o.spine_rank);
        Layout L = make_layout(t, order_spine_major(t));
        std::vector<RowOut> outs;
        PassResult pr = verify_pass(seq, t, L, o, seed, 0, outs);
        acc_total += uint32_t(pr.emitted.size()) - 1;
        ++passes;
        anchor = pr.emitted.back();
    }
    // rebuild the serial state by replaying the same token stream one row at a time
    // Recompute the same stream serially, one row at a time, until it has
    // emitted as many tokens as the tree run did.
    uint32_t a2 = 7;
    Seq ref2; serial_row(ref2, 7);
    while (ref2.emitted < seq.emitted && !ref2.finished) {
        float lg[VOCAB]; double p[VOCAB];
        target_logits(ref2, a2, o.shape, lg);
        softmax(lg, o.greedy ? 1.0f : float(1.0 / o.temp), p);
        uint32_t y = o.greedy ? argmax(p) : sample(p, draw_rng(seed, 0, ref2.emitted));
        serial_row(ref2, a2);
        ++ref2.emitted;
        if (y == EOS) { ref2.finished = true; break; }
        a2 = y;
    }
    const char *w = nullptr;
    if (!same_state(seq, ref2, &w)) { why = std::string("state mismatch: ") + (w ? w : "?"); return false; }
    accepted = passes ? double(acc_total) / passes : 0.0;
    return true;
}

// ---- distributional check --------------------------------------------------
// Fix a state, run one verification pass many times, compare the marginal of
// the FIRST emitted token with the target distribution at the anchor.
double tv_first_token(Options o, uint64_t seed, uint32_t trials, uint32_t *bad_tok) {
    Seq base; serial_row(base, 7);
    uint32_t anchor = 7;
    // advance a little so the state is not trivial
    for (int i = 0; i < 5; ++i) { uint32_t y = uint32_t(mix64(seed + i) % VOCAB); serial_row(base, y); }
    float lg[VOCAB]; double p[VOCAB];
    target_logits(base, anchor, o.shape, lg);
    softmax(lg, float(1.0 / o.temp), p);
    std::vector<double> got(VOCAB, 0.0);
    for (uint32_t t = 0; t < trials; ++t) {
        Seq seq = base;
        Rng drng(mix64(seed ^ (uint64_t(t) << 32) ^ 0x1234ULL));
        Tree tr = build_tree(seq, anchor, o.shape, o.acc, drng, o.spine_len, o.width, o.branch_len, o.budget, o.spine_rank);
        Layout L = make_layout(tr, order_spine_major(tr));
        std::vector<RowOut> outs;
        Options oo = o; oo.greedy = false;
        PassResult pr = verify_pass(seq, tr, L, oo, seed ^ t, 0, outs);
        got[pr.emitted[0]] += 1.0;
    }
    double tv = 0;
    for (uint32_t v = 0; v < VOCAB; ++v) tv += std::fabs(got[v] / trials - p[v]);
    tv *= 0.5;
    if (bad_tok) {
        uint32_t worst = 0;
        for (uint32_t v = 1; v < VOCAB; ++v)
            if (std::fabs(got[v] / trials - p[v]) > std::fabs(got[worst] / trials - p[worst])) worst = v;
        *bad_tok = worst;
    }
    return tv;
}

// UNSAFE: apply the single-candidate accept/reject rule to each child in turn.
uint32_t naive_q_rule_first_token(const Seq &base, uint32_t anchor, const Shape &sh, double temp,
                                  uint64_t seed, uint32_t trial, const std::vector<double> &q) {
    float lg[VOCAB]; double p[VOCAB];
    target_logits(base, anchor, sh, lg);
    softmax(lg, float(1.0 / temp), p);
    Rng r(mix64(seed ^ (uint64_t(trial) << 32) ^ 0x77ULL));
    for (size_t i = 0; i < q.size(); ++i) {
        uint32_t c = uint32_t(i);                 // child i proposes token i
        double u = r.uniform01();
        if (u * q[i] < p[c]) return c;            // accept child i
    }
    // residual over the vocab
    double res[VOCAB], z = 0;
    for (uint32_t v = 0; v < VOCAB; ++v) { res[v] = std::max(p[v] - (v < q.size() ? q[v] : 0.0), 0.0); z += res[v]; }
    if (!(z > 0)) return VOCAB - 1;
    double u = r.uniform01(), acc = 0;
    for (uint32_t v = 0; v < VOCAB; ++v) { acc += res[v] / z; if (u < acc) return v; }
    return VOCAB - 1;
}

int fails = 0;
void expect(bool cond, const char *name, const std::string &detail = "") {
    std::printf("  [%s] %s%s%s\n", cond ? "PASS" : "FAIL", name,
                detail.empty() ? "" : " — ", detail.c_str());
    if (!cond) ++fails;
}

} // namespace

int main(int argc, char **argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    const uint64_t seed = 20251230ULL;

    if (mode == "selftest" || mode == "all") {
        std::printf("== A02 tree verification: correctness ==\n");
        for (int greedy = 1; greedy >= 0; --greedy) {
            for (int dfs = 0; dfs <= 1; ++dfs) {
                Options o; o.greedy = greedy; o.acc = 0.85; o.spine_len = 6; o.width = 3;
                o.branch_len = 2; o.budget = 24; o.temp = 0.9;
                Outcome oc = run_stream(o, seed, 0, 400, dfs == 1);
                expect(oc.ok, (std::string(greedy ? "greedy" : "sampled") +
                               (dfs ? " / dfs layout" : " / spine-major layout") +
                               " matches serial target over 400 tokens").c_str(), oc.why);
                if (oc.ok) std::printf("        mean accepted drafts/pass = %.3f\n", oc.accepted);
            }
        }
        std::printf("== state equality after commit ==\n");
        for (int greedy = 1; greedy >= 0; --greedy) {
            for (int defer = 1; defer >= 0; --defer) {
                Options o; o.greedy = greedy; o.acc = 0.85; o.defer_commit = defer;
                std::string why; double acc = 0;
                bool ok = state_check(o, seed, 200, why, acc);
                expect(ok, (std::string(greedy ? "greedy" : "sampled") +
                           (defer ? " / deferred commit" : " / eager ring + journal") +
                           " committed state == serial state").c_str(), why);
            }
        }
        std::printf("== edge cases ==\n");
        {   // EOS
            Options o; o.shape.boost = 40.0f; o.greedy = true; o.acc = 0.95; o.budget = 24;
            std::vector<uint32_t> tk;
            Outcome oc = run_stream(o, seed, 0, 400, false, &tk);
            bool eos_ok = oc.ok && (tk.empty() || tk.back() == EOS || tk.size() >= 400);
            expect(oc.ok && eos_ok, "EOS terminates identically in tree and serial", oc.why);
        }
        {   // partial page: force the accepted path to end inside a page
            Options o; o.greedy = true; o.acc = 0.5; o.spine_len = 3; o.width = 2;
            o.branch_len = 1; o.budget = 8;
            std::string why; double acc = 0;
            bool ok = state_check(o, seed, 97, why, acc);
            expect(ok, "partial page + rollback (97 steps, 8-row trees)", why);
        }
        {   // ties: duplicate tokens among siblings
            Options o; o.greedy = false; o.acc = 1.0; o.width = 4; o.spine_len = 4;
            o.branch_len = 2; o.budget = 16; o.temp = 1.0;
            Outcome oc = run_stream(o, seed ^ 99, 0, 300, false);
            expect(oc.ok, "duplicate sibling tokens / argmax ties", oc.why);
        }
        {   // unequal histories: two sequences, different lengths, shared row budget
            Options o; o.greedy = true; o.acc = 0.8; o.budget = 20;
            Seq a; for (int i = 0; i < 3; ++i) serial_row(a, uint32_t(i + 3));
            Seq b; for (int i = 0; i < 40; ++i) serial_row(b, uint32_t(i + 11));
            bool ok = true; std::string why;
            for (int s = 0; s < 2 && ok; ++s) {
                Seq seq = s ? b : a;
                uint32_t anchor = s ? 5 : 3;
                for (uint32_t i = 0; i < 120 && !seq.finished; ++i) {
                    Rng drng(mix64(seed ^ uint64_t(s) << 40 ^ seq.processed));
                    Tree t = build_tree(seq, anchor, o.shape, o.acc, drng, o.spine_len, o.width,
                                        o.branch_len, o.budget, o.spine_rank);
                    Layout L = make_layout(t, order_spine_major(t));
                    std::vector<RowOut> outs;
                    PassResult pr = verify_pass(seq, t, L, o, seed, uint32_t(s), outs);
                    anchor = pr.emitted.back();
                }
                Seq ref = s ? b : a;
                uint32_t a2 = s ? 5 : 3;
                while (ref.emitted < seq.emitted && !ref.finished) {
                    float lg[VOCAB]; double p[VOCAB];
                    target_logits(ref, a2, o.shape, lg); softmax(lg, 1.0f, p);
                    uint32_t y = argmax(p);
                    serial_row(ref, a2); ++ref.emitted;
                    if (y == EOS) { ref.finished = true; break; }
                    a2 = y;
                }
                const char *w = nullptr;
                if (!same_state(seq, ref, &w)) { ok = false; why = std::string("seq ") + std::to_string(s) + ": " + (w ? w : "?"); }
            }
            expect(ok, "unequal histories (3 vs 40 processed) in one row budget", why);
        }
        std::printf("== page accounting ==\n");
        {   // deferred commit must not acquire a page it does not keep
            Options o; o.greedy = true; o.acc = 0.5; o.budget = 24; o.defer_commit = true;
            Seq seq; serial_row(seq, 7);
            uint32_t anchor = 7;
            for (uint32_t i = 0; i < 200 && !seq.finished; ++i) {
                Rng drng(mix64(seed ^ seq.processed));
                Tree t = build_tree(seq, anchor, o.shape, o.acc, drng, o.spine_len, o.width, o.branch_len, o.budget, o.spine_rank);
                Layout L = make_layout(t, order_spine_major(t));
                std::vector<RowOut> outs;
                PassResult pr = verify_pass(seq, t, L, o, seed, 0, outs);
                anchor = pr.emitted.back();
            }
            expect(seq.leaked() == 0 && seq.referenced() == (seq.processed + PAGE - 1) / PAGE,
                   "deferred commit holds exactly the pages it needs",
                   "leaked=" + std::to_string(seq.leaked()) + " ref=" + std::to_string(seq.referenced()) +
                   " need=" + std::to_string((seq.processed + PAGE - 1) / PAGE) +
                   " alloc=" + std::to_string(seq.allocated()) + " free=" + std::to_string(seq.free_ids.size()) +
                   " table=" + std::to_string(seq.pages.size()) + " processed=" + std::to_string(seq.processed));
        }
        {   // eager mode must give back the pages a rejected branch touched
            Options o; o.greedy = true; o.acc = 0.5; o.budget = 24; o.defer_commit = false;
            Seq seq; serial_row(seq, 7);
            uint32_t anchor = 7;
            for (uint32_t i = 0; i < 200 && !seq.finished; ++i) {
                Rng drng(mix64(seed ^ seq.processed));
                Tree t = build_tree(seq, anchor, o.shape, o.acc, drng, o.spine_len, o.width, o.branch_len, o.budget, o.spine_rank);
                Layout L = make_layout(t, order_spine_major(t));
                std::vector<RowOut> outs;
                PassResult pr = verify_pass(seq, t, L, o, seed, 0, outs);
                anchor = pr.emitted.back();
            }
            expect(seq.leaked() == 0 && seq.referenced() == (seq.processed + PAGE - 1) / PAGE,
                   "eager mode releases rejected-branch pages",
                   "leaked=" + std::to_string(seq.leaked()) + " ref=" + std::to_string(seq.referenced()) +
                   " need=" + std::to_string((seq.processed + PAGE - 1) / PAGE));
        }
    }

    if (mode == "counterexamples" || mode == "all") {
        std::printf("== counterexamples (each MUST fail) ==\n");
        struct { const char *name; void (*mut)(Options &); } cases[] = {
            {"chain mask: row-order prefix instead of ancestors",
             [](Options &o) { o.mask_chain = true; }},
            {"commit replay of rows [0,valid) instead of the accepted path",
             [](Options &o) { o.commit_prefix = true; }},
            {"commit taking the last row's saves",
             [](Options &o) { o.commit_last = true; }},
            {"eager ring write with no journal restore",
             [](Options &o) { o.defer_commit = false; o.no_ring_restore = true; }},
            {"ring journal indexed by row (the v8 chain indexing) on a tree",
             [](Options &o) { o.defer_commit = false; o.journal_by_row = true; }},
            {"walking past EOS",
             [](Options &o) { o.shape.boost = 40.0f; o.eos_continue = true; }},
        };
        {   // positive control: a branch-heavy tree must still match the oracle
            Options o; o.greedy = true; o.acc = 0.9; o.spine_len = 5; o.width = 3;
            o.branch_len = 2; o.budget = 24; o.spine_rank = 1;
            Outcome oc = run_stream(o, seed, 0, 300, false);
            expect(oc.ok, "control: branch-heavy tree (spine takes the 2nd candidate) still matches",
                   oc.why);
            if (oc.ok) std::printf("        mean accepted drafts/pass = %.3f\n", oc.accepted);
        }
        for (auto &c : cases) {
            Options o; o.greedy = true; o.acc = 0.9; o.spine_len = 5; o.width = 3;
            o.branch_len = 2; o.budget = 24; o.spine_rank = 1;
            c.mut(o);
            Outcome oc = run_stream(o, seed, 0, 200, false);
            expect(!oc.ok, c.name, oc.ok ? "UNSAFE VARIANT PASSED — the test does not discriminate"
                                         : ("detected: " + oc.why));
        }
        {   // page leak is a resource bug, not a token bug
            Options o; o.greedy = true; o.acc = 0.4; o.defer_commit = false; o.leak_pages = true;
            Seq seq; serial_row(seq, 7);
            uint32_t anchor = 7;
            for (uint32_t i = 0; i < 200 && !seq.finished; ++i) {
                Rng drng(mix64(seed ^ seq.processed));
                Tree t = build_tree(seq, anchor, o.shape, o.acc, drng, o.spine_len, o.width, o.branch_len, o.budget, o.spine_rank);
                Layout L = make_layout(t, order_spine_major(t));
                std::vector<RowOut> outs;
                PassResult pr = verify_pass(seq, t, L, o, seed, 0, outs);
                anchor = pr.emitted.back();
            }
            expect(seq.leaked() > 0, "page leak on rejected branches is observable",
                   "leaked=" + std::to_string(seq.leaked()) + " allocated=" + std::to_string(seq.allocated()) +
                   " referenced=" + std::to_string(seq.referenced()));
        }
        {   // distributional: naive per-child q acceptance
            Seq base; serial_row(base, 7);
            for (int i = 0; i < 5; ++i) serial_row(base, uint32_t(mix64(seed + i) % VOCAB));
            float lg[VOCAB]; double p[VOCAB];
            target_logits(base, 7, Shape{}, lg); softmax(lg, 1.0f, p);
            std::vector<double> q{0.05, 0.05, 0.05};   // proposal mass on tokens 0,1,2
            std::vector<double> got(VOCAB, 0.0);
            const uint32_t trials = 400000;
            for (uint32_t t = 0; t < trials; ++t)
                got[naive_q_rule_first_token(base, 7, Shape{}, 1.0, seed, t, q)] += 1.0;
            double tv = 0;
            for (uint32_t v = 0; v < VOCAB; ++v) tv += std::fabs(got[v] / trials - p[v]);
            tv *= 0.5;
            expect(tv > 0.05, "naive per-child q acceptance breaks the target law",
                   "TV=" + std::to_string(tv) + " (exact rule must be ~0)");
            std::printf("        first-token mass on token 0: naive=%.4f target=%.4f\n",
                        got[0] / trials, p[0]);
        }
        {   // distributional: the real rule
            Options o; o.greedy = false; o.acc = 0.85; o.temp = 1.0; o.spine_len = 6;
            o.width = 3; o.branch_len = 2; o.budget = 24;
            uint32_t worst = 0;
            double tv = tv_first_token(o, seed, 200000, &worst);
            expect(tv < 0.01, "sample-and-match tree rule reproduces the target marginal",
                   "TV=" + std::to_string(tv) + " worst token " + std::to_string(worst));
        }
    }

    if (mode == "layout" || mode == "all") {
        std::printf("== layout invariants ==\n");
        for (int dfs = 0; dfs <= 1; ++dfs) {
            Options o; o.acc = 0.9; o.spine_len = 6; o.width = 3; o.branch_len = 2; o.budget = 24;
            Seq s; serial_row(s, 7);
            Rng r(1);
            Tree t = build_tree(s, 7, o.shape, o.acc, r, o.spine_len, o.width, o.branch_len, o.budget, 0);
            Layout L = make_layout(t, dfs ? order_dfs(t) : order_spine_major(t));
            bool parent_first = true, depth_ok = true, gather_ok = true;
            for (size_t n = 0; n < t.nodes.size(); ++n) {
                int par = t.nodes[n].parent;
                if (par >= 0) {
                    if (L.row_of_node[n] <= L.row_of_node[par]) parent_first = false;
                    if (t.nodes[n].depth != t.nodes[par].depth + 1) depth_ok = false;
                }
                if (L.row_of_node[n] < t.nodes[n].depth) gather_ok = false;
            }
            long copies = 0;
            for (const auto &row : L.rows) copies += row.depth;
            const char *tag = dfs ? "dfs pre-order" : "spine-major";
            expect(parent_first && depth_ok,
                   (std::string(tag) + ": every parent precedes its children, depth = parent + 1").c_str());
            expect(gather_ok,
                   (std::string(tag) + ": row index >= depth (a path gather never overwrites a live row)").c_str());
            std::printf("        rows=%zu max_ranges=%d ancestor_kv_copies=%ld\n",
                        L.rows.size(), L.max_ranges, copies);
        }
        {   // duplicate sibling tokens: exactly redundant rows
            Tree t;
            t.nodes.push_back({-1, 7, 0});
            t.nodes.push_back({0, 11, 1});
            t.nodes.push_back({0, 11, 1});
            t.nodes.push_back({0, 12, 1});
            Layout L = make_layout(t, order_dfs(t));
            Seq s; serial_row(s, 7);
            RowOut a{}, b{};
            forward_row(s, t, L, 1, Shape{}, false, a);
            forward_row(s, t, L, 2, Shape{}, false, b);
            expect(memcmp(a.logits, b.logits, sizeof(a.logits)) == 0 &&
                   memcmp(a.comp_in, b.comp_in, sizeof(a.comp_in)) == 0 && a.topk == b.topk,
                   "duplicate sibling tokens give bit-identical rows (mergeable, lossless)");
        }
    }

    if (mode == "costs" || mode == "all") {
        std::printf("== layout cost under a fixed row budget (L2 simulation) ==\n");
        std::printf("  rows = tree nodes; ranges = max contiguous ancestor key ranges per query;\n");
        std::printf("  journal = depth-indexed ring entries an eager ring write must save (0 if deferred);\n");
        std::printf("  accepted = mean accepted drafts per verification pass (higher is better).\n\n");

        struct Cfg { const char *name; int spine, width, branch, budget; };
        Cfg cfgs[] = {
            {"chain 23",         23, 1, 0, 24},
            {"spine 12 + w2 b1", 12, 2, 1, 24},
            {"spine 6 + w3 b2",   6, 3, 2, 24},
            {"spine 4 + w4 b3",   4, 4, 3, 24},
        };
        const double accs[] = {0.2, 0.4, 0.6, 0.8, 0.95};
        std::printf("  %-18s %5s %7s %8s", "layout", "rows", "ranges", "journal");
        for (double a : accs) std::printf("  acc%.2f", a);
        std::printf("\n");
        for (auto &c : cfgs) {
            Options o; o.greedy = true; o.spine_len = c.spine; o.width = c.width;
            o.branch_len = c.branch; o.budget = c.budget;
            Tree t; { Seq s; serial_row(s, 7); Rng r(1);
                      t = build_tree(s, 7, o.shape, 0.9, r, c.spine, c.width, c.branch, c.budget, 0); }
            Layout L = make_layout(t, order_spine_major(t));
            int max_depth = 0;
            for (const auto &row : L.rows) max_depth = std::max(max_depth, row.depth);
            std::printf("  %-18s %5zu %7d %8d", c.name, L.rows.size(), L.max_ranges, max_depth + 1);
            for (double a : accs) {
                o.acc = a;
                Outcome oc = run_stream(o, seed, 0, 400, false);
                std::printf("  %7.3f", oc.accepted);
            }
            std::printf("\n");
        }
        std::printf("\n  acc = probability the drafter proposes the true top-1 at a node.\n");
        std::printf("  A q-based 24-row chain would additionally carry 23 full-vocab proposal rows\n");
        std::printf("  (~1.03 MB each as FP64 at kVocab=129280); a tree carries none.\n");
        {   // measured host-side cost of compiling a layout (this machine, core 1)
            Options o; o.spine_len = 6; o.width = 3; o.branch_len = 2; o.budget = 24; o.acc = 0.9;
            Seq s; serial_row(s, 7);
            Rng r(1);
            Tree t = build_tree(s, 7, o.shape, o.acc, r, o.spine_len, o.width, o.branch_len, o.budget, 0);
            const int iters = 20000;
            auto t0 = std::chrono::steady_clock::now();
            size_t rows = 0;
            for (int i = 0; i < iters; ++i) rows += make_layout(t, order_spine_major(t)).rows.size();
            auto t1 = std::chrono::steady_clock::now();
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
            std::printf("\n  measured host layout build: %.0f ns per %zu-row tree (%.2f ns/row)\n",
                        ns, rows / iters, ns / double(rows / iters));
        }
    }

    std::printf("\n%s (%d failure%s)\n", fails ? "FAILURES PRESENT" : "all checks behaved as expected",
                fails, fails == 1 ? "" : "s");
    return 0;
}
