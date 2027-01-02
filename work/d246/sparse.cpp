#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace d246 {

constexpr unsigned T = 2051, D = 64, H = 4, V = 256, N = 4, I = 128;
constexpr unsigned LIMIT = 2048, RANKS = 3, PAGE = 64;
constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;
constexpr uint64_t FNV_PRIME = 1099511628211ULL;

using Words = std::vector<uint16_t>;
using F = std::vector<float>;

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error(msg);
}

inline uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float real_of(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float expand(uint16_t b) { return real_of(uint32_t(b) << 16); }
inline uint16_t bf16_rne(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline uint16_t bf16_checked(float f) {
    const uint16_t y = bf16_rne(f);
    require(std::isfinite(expand(y)), "nonfinite BF16");
    return y;
}
inline float sigmoid_decl(float x) { return float(1.0 / (1.0 + std::exp(-(double)x))); }

inline uint64_t fnv(const void *p, size_t n, uint64_t h = FNV_OFFSET) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= FNV_PRIME;
    }
    return h;
}

enum class Mode { linear, pow2, qorder };

const char *mode_name(Mode m) {
    switch (m) {
        case Mode::linear: return "linear";
        case Mode::pow2: return "pow2";
        case Mode::qorder: return "qorder";
    }
    throw std::logic_error("mode");
}

struct Block {
    float scale = 0.f;
    std::array<uint8_t, I> codes{};
};
using Pair = std::array<Block, 2>;
struct Row {
    Pair k, v;
    Block key;
};
static_assert(sizeof(Block) == 132, "block bytes");
static_assert(sizeof(Row) == 660, "row bytes");

float MAG[128];

void init_mag() {
    for (unsigned c = 0; c < 128; ++c) {
        MAG[c] = std::ldexp(float(c < 8 ? c : 8 + (c & 7)), int(std::max(1u, c >> 3)) - 10);
    }
}

Block encode_block(const uint16_t *x, Mode mode) {
    float peak = 0.f;
    for (unsigned i = 0; i < I; ++i) peak = std::max(peak, std::abs(expand(x[i])));
    Block b{};
    float s = peak == 0.f ? 1.f : peak / 448.f;
    if (mode == Mode::pow2) s = std::exp2(std::ceil(std::log2(s)));
    else if (mode == Mode::qorder) s = expand(bf16_rne(s));
    b.scale = s;
    require(std::isfinite(b.scale) && b.scale > 0.f, "cache scale");
    for (unsigned i = 0; i < I; ++i) {
        float a = std::abs(expand(x[i])) / b.scale;
        int e = a < 0.015625f ? 1 : std::ilogb(a) + 7;
        int u = int(std::nearbyint(std::ldexp(a, 10 - e))) + (e - 1) * 8;
        b.codes[i] = uint8_t(std::min(u, 126) | ((x[i] >> 8) & 128));
    }
    return b;
}

inline void decode_block(const Block &b, float *out) {
    for (unsigned j = 0; j < I; ++j) {
        const uint8_t c = b.codes[j];
        const float r = MAG[c & 127];
        out[j] = (c & 128 ? -r : r) * b.scale;
    }
}

struct DecRow {
    std::array<float, I> key, k0, k1, v0, v1;
};
void decode_row(const Row &row, DecRow &d) {
    decode_block(row.key, d.key.data());
    decode_block(row.k[0], d.k0.data());
    decode_block(row.k[1], d.k1.data());
    decode_block(row.v[0], d.v0.data());
    decode_block(row.v[1], d.v1.data());
}

struct Model {
    F attn_read, attn_norm;
    F wq, wk, wv, wo;
    F qw, qb;
    F iq, ik, iw;
    F kw, kb;

    static void read_words(std::ifstream &in, F &dst, size_t n, const char *what) {
        Words w(n);
        in.read(reinterpret_cast<char *>(w.data()), std::streamsize(n * sizeof(uint16_t)));
        require(bool(in) && size_t(in.gcount()) == n * sizeof(uint16_t), what);
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) dst[i] = expand(w[i]);
    }
    void load(const char *path) {
        std::ifstream in(path, std::ios::binary);
        require(bool(in), "open model");
        char magic[8];
        in.read(magic, 8);
        require(bool(in) && std::memcmp(magic, "HM246M01", 8) == 0, "model magic");
        uint32_t hdr[10];
        in.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        require(bool(in), "model header");
        require(hdr[0] == 1 && hdr[1] == D && hdr[2] == H && hdr[3] == V && hdr[4] == N &&
                hdr[5] == I && hdr[6] == T && hdr[7] == LIMIT && hdr[8] == RANKS && hdr[9] == PAGE,
                "model header values");
        read_words(in, attn_read, 3, "attn read");
        read_words(in, attn_norm, D, "attn norm");
        read_words(in, wq, H * V * D, "wq");
        read_words(in, wk, V * D, "wk");
        read_words(in, wv, V * D, "wv");
        read_words(in, wo, D * H * V, "wo");
        read_words(in, qw, D, "qnorm w");
        read_words(in, qb, D, "qnorm b");
        read_words(in, iq, N * I * D, "iq");
        read_words(in, ik, I * D, "ik");
        read_words(in, iw, N * D, "iw");
        read_words(in, kw, I, "knorm w");
        read_words(in, kb, I, "knorm b");
        require(in.peek() == std::char_traits<char>::eof(), "model trailing bytes");
    }
};

Words read_streams(const char *path) {
    Words s(T * 3 * D);
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "open streams");
    in.read(reinterpret_cast<char *>(s.data()), std::streamsize(s.size() * sizeof(uint16_t)));
    require(bool(in) && size_t(in.gcount()) == s.size() * sizeof(uint16_t), "streams read");
    require(in.peek() == std::char_traits<char>::eof(), "streams trailing");
    return s;
}

F expand_words(const Words &w) {
    F f(w.size());
    for (size_t i = 0; i < w.size(); ++i) f[i] = expand(w[i]);
    return f;
}

Words rounded(const F &x) {
    Words y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = bf16_checked(x[i]);
    return y;
}

Words rms_norm(const Words &x, const F &g) {
    require(x.size() == D && g.size() == D, "rms size");
    float ss = 0.f;
    for (uint16_t a : x) ss += expand(a) * expand(a);
    float inv = float(1. / std::sqrt(double(ss / D) + double(1.e-5f)));
    Words y(D);
    for (unsigned j = 0; j < D; ++j) y[j] = bf16_checked(expand(x[j]) * inv * g[j]);
    return y;
}

Words read_norm(const Model &m, const Words &x) {
    require(x.size() == 3 * D, "read size");
    F mix(D, 0.f);
    for (unsigned s = 0; s < 3; ++s) {
        float g = expand(bf16_checked(sigmoid_decl(m.attn_read[s])));
        for (unsigned j = 0; j < D; ++j) mix[j] += g * expand(x[s * D + j]);
    }
    return rms_norm(rounded(mix), m.attn_norm);
}

Words norm_affine(const Words &x, const F &w, const F &b) {
    require(x.size() == w.size() && w.size() == b.size(), "index norm");
    float avg = 0.f, var = 0.f;
    for (uint16_t a : x) avg += expand(a);
    avg /= float(x.size());
    for (uint16_t a : x) {
        float d = expand(a) - avg;
        var += d * d;
    }
    float inv = float(1. / std::sqrt(double(var / x.size()) + double(1.e-6f)));
    Words y(x.size());
    for (unsigned i = 0; i < x.size(); ++i)
        y[i] = bf16_checked((expand(x[i]) - avg) * inv * w[i] + b[i]);
    return y;
}

Words project_range(const F &W, const F &xf, unsigned row_start, unsigned row_count) {
    require(xf.size() == D && row_start + row_count <= W.size() / D, "projection range");
    Words y(row_count);
    for (unsigned i = 0; i < row_count; ++i) {
        const float *row = W.data() + size_t(row_start + i) * D;
        float acc = 0.f;
        for (unsigned j = 0; j < D; ++j) acc += row[j] * xf[j];
        y[i] = bf16_checked(acc);
    }
    return y;
}

std::pair<unsigned, unsigned> rank_range(unsigned total, unsigned r) {
    unsigned base = total / RANKS, rem = total % RANKS;
    unsigned start = r * base + std::min(r, rem);
    unsigned count = base + (r < rem ? 1u : 0u);
    return {start, start + count};
}

struct Policy {
    const Model *model = nullptr;
    unsigned model_id = 0, stream = 1, layer_group = 5, limit = LIMIT, rank = 0;
    Mode mode = Mode::linear;
};

struct PageInfo {
    uint32_t first = 0, count = 0;
    uint64_t digest = FNV_OFFSET;
};

struct Cache {
    Policy owner;
    Words history;
    std::vector<Row> rows;
    std::vector<DecRow> dec;
    std::vector<PageInfo> pages;
    uint64_t rows_digest = FNV_OFFSET;
};

void validate_identity(const Policy &a, const Policy &b) {
    require(a.model != nullptr && a.model == b.model, "identity mismatch");
    require(a.model_id == b.model_id && a.stream == b.stream && a.layer_group == b.layer_group &&
            a.limit == b.limit && a.rank == b.rank && a.mode == b.mode,
            "identity mismatch");
}

void validate_state(const Cache &c) {
    const size_t exp_pages = (c.rows.size() + PAGE - 1) / PAGE;
    require(c.pages.size() == exp_pages, "stale page count");
    for (size_t i = 0; i < c.pages.size(); ++i) {
        const uint32_t first = uint32_t(i * PAGE);
        const uint32_t count = uint32_t(std::min<size_t>(PAGE, c.rows.size() - first));
        require(c.pages[i].first == first && c.pages[i].count == count, "stale page range");
        const uint64_t d = fnv(c.rows.data() + first, size_t(count) * sizeof(Row));
        require(c.pages[i].digest == d, "stale page digest");
    }
    const uint64_t rd = c.rows.empty() ? FNV_OFFSET
                                       : fnv(c.rows.data(), c.rows.size() * sizeof(Row));
    require(c.rows_digest == rd, "stale state digest");
    require(c.dec.size() == c.rows.size(), "stale decoded count");
}

void push_computed(Cache &c, const Words &x_words, const Row &row, const DecRow &d) {
    require(x_words.size() == 3 * D, "token size");
    require(c.rows.size() < T, "cache overflow");
    c.rows.push_back(row);
    c.dec.push_back(d);
    if (c.rows.size() == 1 || c.rows.size() % PAGE == 1)
        c.pages.push_back(PageInfo{uint32_t(c.rows.size() - 1), 0, FNV_OFFSET});
    auto &pg = c.pages.back();
    pg.digest = fnv(&row, sizeof(Row), pg.digest);
    pg.count++;
    c.rows_digest = fnv(&row, sizeof(Row), c.rows_digest);
    c.history.insert(c.history.end(), x_words.begin(), x_words.end());
}

struct ProjAll {
    Words q, iq, weights;
    Row row;
    DecRow dec;
};

ProjAll compute_all(const Model &m, const Words &input, Mode mode) {
    require(input.size() == D, "input size");
    F xf = expand_words(input);
    Words k = project_range(m.wk, xf, 0, V);
    Words v = project_range(m.wv, xf, 0, V);
    Words iq_in = norm_affine(input, m.qw, m.qb);
    F iqf = expand_words(iq_in);
    Words ik = norm_affine(project_range(m.ik, xf, 0, I), m.kw, m.kb);
    ProjAll p;
    p.q = project_range(m.wq, xf, 0, H * V);
    p.iq = project_range(m.iq, iqf, 0, N * I);
    p.weights = project_range(m.iw, xf, 0, N);
    p.row.k[0] = encode_block(k.data(), mode);
    p.row.k[1] = encode_block(k.data() + I, mode);
    p.row.v[0] = encode_block(v.data(), mode);
    p.row.v[1] = encode_block(v.data() + I, mode);
    p.row.key = encode_block(ik.data(), mode);
    decode_row(p.row, p.dec);
    return p;
}

struct ProjRank {
    Words q, iq, weights;
    Row row;
    DecRow dec;
    unsigned hstart = 0, hcount = 0, istart = 0, icount = 0;
};

ProjRank compute_rank(const Model &m, const Words &input, Mode mode, unsigned r) {
    require(input.size() == D, "input size");
    F xf = expand_words(input);
    Words k = project_range(m.wk, xf, 0, V);
    Words v = project_range(m.wv, xf, 0, V);
    Words ik = norm_affine(project_range(m.ik, xf, 0, I), m.kw, m.kb);
    auto [hs, he] = rank_range(H, r);
    auto [is, ie] = rank_range(N, r);
    ProjRank p;
    p.hstart = hs;
    p.hcount = he - hs;
    p.istart = is;
    p.icount = ie - is;
    Words iq_in = norm_affine(input, m.qw, m.qb);
    F iqf = expand_words(iq_in);
    p.q = project_range(m.wq, xf, hs * V, p.hcount * V);
    p.iq = project_range(m.iq, iqf, is * I, p.icount * I);
    p.weights = project_range(m.iw, xf, is, p.icount);
    p.row.k[0] = encode_block(k.data(), mode);
    p.row.k[1] = encode_block(k.data() + I, mode);
    p.row.v[0] = encode_block(v.data(), mode);
    p.row.v[1] = encode_block(v.data() + I, mode);
    p.row.key = encode_block(ik.data(), mode);
    decode_row(p.row, p.dec);
    return p;
}

F partial_scores(const Cache &c, const Words &iq_slice, const Words &weights_slice,
                 unsigned n_heads, size_t t) {
    F p(t + 1, 0.f);
    for (unsigned h = 0; h < n_heads; ++h) {
        Block qb = encode_block(iq_slice.data() + size_t(h) * I, c.owner.mode);
        float qd[I];
        decode_block(qb, qd);
        const float w = expand(weights_slice[h]);
        for (size_t i = 0; i <= t; ++i) {
            const float *kd = c.dec[i].key.data();
            float dot = 0.f;
            for (unsigned j = 0; j < I; ++j) dot += qd[j] * kd[j];
            const float contrib = std::max(0.f, dot) * w * (1.f / 32.f);
            p[i] += contrib;
        }
    }
    return p;
}

F combine_scores(const std::vector<F> &partials) {
    require(!partials.empty(), "partials empty");
    F s(partials[0].size(), 0.f);
    for (const auto &p : partials) {
        require(p.size() == s.size(), "partial size");
        for (size_t i = 0; i < s.size(); ++i) s[i] += p[i];
    }
    return s;
}

std::vector<uint32_t> select_prefix(const F &scores, unsigned limit) {
    std::vector<unsigned> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0u);
    for (float x : scores) require(std::isfinite(x), "nonfinite index score");
    std::stable_sort(ids.begin(), ids.end(),
                     [&](unsigned i, unsigned j) { return scores[i] > scores[j]; });
    ids.resize(std::min<size_t>(limit, ids.size()));
    std::sort(ids.begin(), ids.end());
    return std::vector<uint32_t>(ids.begin(), ids.end());
}

void validate_selection(const F &scores, const std::vector<uint32_t> &ids, unsigned limit) {
    const size_t n = scores.size();
    const size_t k = std::min<size_t>(limit, n);
    require(ids.size() == k, "topk count");
    for (size_t i = 0; i < ids.size(); ++i) {
        require(ids[i] < n, "topk causal");
        if (i) require(ids[i - 1] < ids[i], "topk sorted unique");
    }
    if (k == n) {
        for (size_t i = 0; i < n; ++i) require(ids[i] == i, "topk full");
        return;
    }
    float thr = scores[ids[0]];
    for (uint32_t id : ids) thr = std::min(thr, scores[id]);
    std::vector<uint8_t> selected(n, 0);
    for (uint32_t id : ids) selected[id] = 1;
    size_t greater = 0;
    for (float x : scores) if (x > thr) ++greater;
    require(greater <= k, "topk greater count");
    for (size_t i = 0; i < n; ++i)
        if (scores[i] > thr) require(selected[i] == 1, "topk missing greater");
    const size_t need = k - greater;
    std::vector<uint32_t> expected_tie, got_tie;
    for (size_t i = 0; i < n && expected_tie.size() < need; ++i)
        if (scores[i] == thr) expected_tie.push_back(uint32_t(i));
    for (uint32_t id : ids) if (scores[id] == thr) got_tie.push_back(id);
    require(got_tie == expected_tie, "topk tie lower position");
}

bool is_checkpoint(size_t t) {
    static constexpr unsigned cps[] = {0, 1, 2, 63, 64, 1023, 2046, 2047, 2048, 2049, 2050};
    for (unsigned c : cps) if (c == t) return true;
    return false;
}

std::vector<float> attn_wo_partial(const Model &m, const Words &q_local, unsigned hstart,
                                   unsigned hcount, const std::vector<DecRow> &dec,
                                   const std::vector<uint32_t> &ids) {
    require(q_local.size() == size_t(hcount) * V, "q slice");
    require(!ids.empty(), "empty selected");
    Words heads_local(size_t(hcount) * V);
    F qf(V);
    for (unsigned lh = 0; lh < hcount; ++lh) {
        for (unsigned j = 0; j < V; ++j) qf[j] = expand(q_local[size_t(lh) * V + j]);
        F logits(ids.size());
        for (size_t b = 0; b < ids.size(); ++b) {
            const DecRow &dr = dec[ids[b]];
            float dot = 0.f;
            for (unsigned j = 0; j < V; ++j) {
                const float kk = j < I ? dr.k0[j] : dr.k1[j - I];
                dot += qf[j] * kk;
            }
            logits[b] = dot * (1.f / 16.f);
        }
        const float peak = *std::max_element(logits.begin(), logits.end());
        float sum = 0.f;
        for (float &x : logits) {
            x = float(std::exp(double(x - peak)));
            sum += x;
        }
        for (unsigned j = 0; j < V; ++j) {
            float val = 0.f;
            for (size_t b = 0; b < ids.size(); ++b) {
                const DecRow &dr = dec[ids[b]];
                const float vv = j < I ? dr.v0[j] : dr.v1[j - I];
                val += (logits[b] / sum) * vv;
            }
            heads_local[size_t(lh) * V + j] = bf16_checked(val);
        }
    }
    F p(D, 0.f);
    for (unsigned i = 0; i < D; ++i) {
        float acc = 0.f;
        for (unsigned jj = 0; jj < hcount * V; ++jj)
            acc += m.wo[size_t(i) * H * V + size_t(hstart) * V + jj] *
                   expand(heads_local[jj]);
        p[i] = acc;
    }
    return p;
}

Words attn_output(const Model &m, const Words &q_all, const std::vector<DecRow> &dec,
                  const std::vector<uint32_t> &ids) {
    F y(D, 0.f);
    for (unsigned r = 0; r < RANKS; ++r) {
        auto [hs, he] = rank_range(H, r);
        const unsigned hc = he - hs;
        Words q_local(q_all.begin() + size_t(hs) * V, q_all.begin() + size_t(he) * V);
        F p = attn_wo_partial(m, q_local, hs, hc, dec, ids);
        for (unsigned i = 0; i < D; ++i) y[i] += p[i];
    }
    return rounded(y);
}

struct TokenOut {
    Row row;
    std::vector<uint16_t> ids;
    Words attn;
    bool has_attn = false;
};

using ChunkOut = std::vector<TokenOut>;

ChunkOut append_chunk(Cache &c, const Policy &id, const Words &prefix, const Words &chunk) {
    validate_identity(c.owner, id);
    validate_state(c);
    require(prefix == c.history, "resume prefix mismatch");
    require(prefix.size() == c.rows.size() * 3 * D, "resume prefix size");
    require(!chunk.empty() && chunk.size() % (3 * D) == 0, "chunk bounds");
    const size_t ntok = chunk.size() / (3 * D);
    require(c.rows.size() + ntok <= T, "chunk bounds");
    ChunkOut out;
    out.reserve(ntok);
    for (size_t k = 0; k < ntok; ++k) {
        const Words x_words(chunk.begin() + long(k * 3 * D),
                            chunk.begin() + long((k + 1) * 3 * D));
        const Words input = read_norm(*id.model, x_words);
        const ProjAll p = compute_all(*id.model, input, id.mode);
        push_computed(c, x_words, p.row, p.dec);
        const size_t t = c.rows.size() - 1;
        std::vector<F> partials;
        for (unsigned r = 0; r < RANKS; ++r) {
            auto [hs, he] = rank_range(N, r);
            const unsigned hc = he - hs;
            Words iq_slice(p.iq.begin() + size_t(hs) * I, p.iq.begin() + size_t(he) * I);
            Words w_slice(p.weights.begin() + hs, p.weights.begin() + he);
            partials.push_back(partial_scores(c, iq_slice, w_slice, hc, t));
        }
        const F scores = combine_scores(partials);
        const std::vector<uint32_t> ids = select_prefix(scores, id.limit);
        validate_selection(scores, ids, id.limit);
        TokenOut to;
        to.row = p.row;
        to.ids.reserve(ids.size());
        for (uint32_t v : ids) to.ids.push_back(uint16_t(v));
        if (is_checkpoint(t)) {
            to.attn = attn_output(*id.model, p.q, c.dec, ids);
            to.has_attn = true;
        }
        out.push_back(std::move(to));
    }
    validate_state(c);
    return out;
}

struct Diff {
    long first_row = -1, first_sel = -1, first_attn = -1;
    size_t row_n = 0, sel_n = 0, attn_n = 0;
};

void compare_token(const TokenOut &a, const TokenOut &b, size_t t, Diff &d) {
    if (std::memcmp(&a.row, &b.row, sizeof(Row)) != 0) {
        if (d.first_row < 0) d.first_row = long(t);
        ++d.row_n;
    }
    if (a.ids != b.ids) {
        if (d.first_sel < 0) d.first_sel = long(t);
        ++d.sel_n;
    }
    if (a.has_attn && b.has_attn && a.attn != b.attn) {
        if (d.first_attn < 0) d.first_attn = long(t);
        ++d.attn_n;
    }
}

Diff compare_range(const ChunkOut &out, const std::vector<TokenOut> &base, size_t start) {
    require(out.size() + start <= base.size(), "compare range");
    Diff d;
    for (size_t i = 0; i < out.size(); ++i)
        compare_token(out[i], base[start + i], start + i, d);
    return d;
}

void require_equal(const Diff &d, const std::string &label) {
    require(d.row_n == 0 && d.sel_n == 0 && d.attn_n == 0,
            label + " drift row=" + std::to_string(d.first_row) +
                " sel=" + std::to_string(d.first_sel) +
                " attn=" + std::to_string(d.first_attn));
}

void write_base_files(const std::vector<TokenOut> &base, const Cache &full) {
    {
        std::ofstream f("rows.bin", std::ios::binary);
        require(bool(f), "rows open");
        f.write(reinterpret_cast<const char *>(full.rows.data()),
                std::streamsize(full.rows.size() * sizeof(Row)));
        require(bool(f), "rows write");
    }
    {
        std::ofstream f("selected.bin", std::ios::binary);
        require(bool(f), "selected open");
        for (const auto &to : base) {
            const uint16_t cnt = uint16_t(to.ids.size());
            f.write(reinterpret_cast<const char *>(&cnt), sizeof(cnt));
            f.write(reinterpret_cast<const char *>(to.ids.data()),
                    std::streamsize(to.ids.size() * sizeof(uint16_t)));
        }
        require(bool(f), "selected write");
    }
    {
        std::ofstream f("attn.bin", std::ios::binary);
        require(bool(f), "attn open");
        uint32_t count = 0;
        for (const auto &to : base) if (to.has_attn) ++count;
        f.write(reinterpret_cast<const char *>(&count), sizeof(count));
        for (size_t t = 0; t < base.size(); ++t) {
            if (!base[t].has_attn) continue;
            const uint32_t tok = uint32_t(t);
            f.write(reinterpret_cast<const char *>(&tok), sizeof(tok));
            f.write(reinterpret_cast<const char *>(base[t].attn.data()),
                    std::streamsize(base[t].attn.size() * sizeof(uint16_t)));
        }
        require(bool(f), "attn write");
    }
}

void print_boundary(const std::vector<TokenOut> &base, size_t t) {
    const auto &to = base[t];
    std::vector<uint8_t> present(t + 1, 0);
    bool inc = false;
    for (uint16_t id : to.ids) {
        require(id <= t, "boundary causal");
        present[id] = 1;
        if (id == t) inc = true;
    }
    std::vector<unsigned> evicted;
    for (size_t i = 0; i <= t; ++i) if (!present[i]) evicted.push_back(unsigned(i));
    std::cout << "BOUNDARY pos=" << t << " rows=" << t + 1 << " selected=" << to.ids.size()
              << " current_included=" << (inc ? 1 : 0) << " evicted=[";
    for (size_t i = 0; i < evicted.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << evicted[i];
    }
    std::cout << "] first=" << to.ids.front() << " last=" << to.ids.back()
              << " id_digest=" << std::hex << fnv(to.ids.data(), to.ids.size() * 2) << std::dec
              << " row_digest=" << std::hex << fnv(&to.row, sizeof(Row)) << std::dec << "\n";
}

void contract_mode() {
    std::cout << "PINNED layer5=loader_group_5 leader=5 pattern=*E source=public/params.json:99,M/hm_ml5_loader.cpp:323-350\n";
    std::cout << "PINNED dsa topk=2048 n_heads=8 head_dim=128 norm_eps=1e-6 fp8_indexer=true fp8_kv_cache=true source=public/params.json:24-34\n";
    std::cout << "PINNED topk_buffer=[max_tokens,index_topk] int32 shared source=public/official-model.txt:711-718,381-390\n";
    std::cout << "PINNED rank_split heads=32->11/11/10 index_heads=8->3/3/2 kv_index_key_replicated source=M/hm_ml5_loader.cpp:394-421,1055-1123\n";
    std::cout << "PINNED layer5=layers.5.* source=M/hm_ml5_loader.cpp:345-346,394-421\n";
    std::cout << "UNSUPPORTED earliest=sparse_mqa_forward_body_absent source=public/official-model.txt:81-103,374-392\n";
    std::cout << "UNSUPPORTED next=cache_writer_scale_and_eviction_policy_at_2048_2049 source=public/params.json:24-34,public/official-model.txt:711-718\n";
}

void compare_mode() {
    Model m;
    m.load("model.bin");
    const Words streams = read_streams("streams.bin");
    std::cout << "PROXY arithmetic=A148_star_129_194_plus_read_norm_A157\n";
    std::cout << "PROXY index_score=sum_rank_order_max(0,dot)*w/32\n";
    std::cout << "PROXY encode=E4M3_peak_over_448_FP32_scale_RNE_codes_126_cap\n";
    std::cout << "PROXY selection=stable_desc_score_lower_position_tie_chronological_ids_limit_2048\n";
    std::cout << "PROXY eviction=topk_exclusion_from_all_causal_rows_current_eligible_not_forced\n";
    std::cout << "PROXY row=660B_key132_K264_V264_A148_layout\n";
    std::cout << "PROXY page=64_rows_host_proxy_not_native_contract\n";
    std::cout << "PROXY miniature=D64_H4_V256_N4_I128_T2051_LIMIT2048_RANKS3\n";
    std::cout << "MINIATURE native=D5632_H32_V256_N8_I128_LIMIT2048\n";

    Policy base_id;
    base_id.model = &m;
    base_id.model_id = 0;
    base_id.stream = 1;
    base_id.layer_group = 5;
    base_id.limit = LIMIT;
    base_id.rank = 0;
    base_id.mode = Mode::linear;

    Cache full;
    full.owner = base_id;
    const size_t c0 = size_t(2048) * 3 * D, c1 = size_t(2049) * 3 * D;
    Words empty;
    Words chunk0(streams.begin(), streams.begin() + long(c0));
    Words chunk1(streams.begin() + long(c0), streams.begin() + long(c1));
    Words chunk2(streams.begin() + long(c1), streams.end());
    Words prefix2048(streams.begin(), streams.begin() + long(c0));
    Words prefix2049(streams.begin(), streams.begin() + long(c1));
    std::vector<TokenOut> base;
    {
        auto p0 = append_chunk(full, base_id, empty, chunk0);
        base.insert(base.end(), p0.begin(), p0.end());
    }
    Cache snap2048 = full;
    {
        auto p1 = append_chunk(full, base_id, prefix2048, chunk1);
        base.insert(base.end(), p1.begin(), p1.end());
    }
    Cache snap2049 = full;
    {
        auto p2 = append_chunk(full, base_id, prefix2049, chunk2);
        base.insert(base.end(), p2.begin(), p2.end());
    }
    require(base.size() == T, "base token count");
    require(full.rows.size() == T && full.pages.size() == 33, "base rows/pages");
    validate_state(snap2048);
    validate_state(snap2049);
    validate_state(full);
    write_base_files(base, full);

    size_t selected_total = 0, current_included = 0;
    for (size_t t = 0; t < base.size(); ++t) {
        selected_total += base[t].ids.size();
        if (std::find(base[t].ids.begin(), base[t].ids.end(), uint16_t(t)) != base[t].ids.end())
            ++current_included;
    }
    std::cout << "BASE tokens=" << base.size() << " rows_bytes=" << full.rows.size() * sizeof(Row)
              << " pages=" << full.pages.size() << " selected_total=" << selected_total
              << " current_included=" << current_included << "\n";
    for (size_t t = 2047; t <= 2050; ++t) print_boundary(base, t);

    // Cold monolithic append from an empty cache.
    {
        Cache cold;
        cold.owner = base_id;
        auto out = append_chunk(cold, base_id, empty, streams);
        Diff d = compare_range(out, base, 0);
        require_equal(d, "cold monolithic");
        require(cold.rows_digest == full.rows_digest && cold.pages.size() == 33, "cold state");
        std::cout << "ARMS cold_monolithic=equal tokens=" << out.size() << "\n";
    }

    // Resume at cache lengths 2048 and 2049 from genuine snapshots.
    {
        Cache r2048 = snap2048;
        auto out = append_chunk(r2048, base_id, prefix2048,
                                Words(streams.begin() + long(c0), streams.end()));
        Diff d = compare_range(out, base, 2048);
        require_equal(d, "resume2048");
        require(snap2048.rows.size() == 2048 && snap2048.history == prefix2048,
                "snapshot 2048 mutated");
        Cache r2049 = snap2049;
        auto o1 = append_chunk(r2049, base_id, prefix2049, chunk2);
        Diff d1 = compare_range(o1, base, 2049);
        require_equal(d1, "resume2049");
        std::cout << "ARMS resume2048=equal resume2049=equal snapshots_unchanged=1\n";
    }

    // Branch append then rollback, plus divergent branch isolation.
    {
        Cache branch = snap2048;
        auto out = append_chunk(branch, base_id, prefix2048,
                                Words(streams.begin() + long(c0), streams.end()));
        Diff d = compare_range(out, base, 2048);
        require_equal(d, "branch same suffix");
        validate_state(snap2048);
        require(snap2048.rows.size() == 2048 && snap2048.history == prefix2048,
                "branch mutated snapshot");
        Words div = streams;
        for (unsigned j = 0; j < 3 * D; ++j) div[size_t(2049) * 3 * D + j] ^= 0x8000;
        Cache branch2 = snap2048;
        Words div_chunk(div.begin() + long(c0), div.end());
        auto out2 = append_chunk(branch2, base_id, prefix2048, div_chunk);
        Diff d2 = compare_range(out2, base, 2048);
        require(d2.row_n > 0 && d2.first_row == 2049, "divergent branch first row");
        require(snap2048.rows.size() == 2048 && snap2048.history == prefix2048,
                "divergent branch mutated snapshot");
        Cache original = snap2048;
        auto out3 = append_chunk(original, base_id, prefix2048,
                                 Words(streams.begin() + long(c0), streams.end()));
        Diff d3 = compare_range(out3, base, 2048);
        require_equal(d3, "rollback original");
        std::cout << "BRANCH same_suffix=equal rollback=equal snapshot_unchanged=1 "
                     "divergent_first_row=" << d2.first_row
                  << " divergent_first_sel=" << d2.first_sel << "\n";
    }

    // Cache identities: independent streams, refusals, stale page/row/state controls.
    size_t refused = 0;
    auto expect_refuse = [&](const std::string &label, const Cache &state, const Policy &id,
                             const Words &prefix, const Words &chunk) {
        Cache attempt = state;
        const size_t rs = attempt.rows.size(), ps = attempt.pages.size(), hs = attempt.history.size();
        const uint64_t rd = attempt.rows_digest;
        bool threw = false;
        try {
            (void)append_chunk(attempt, id, prefix, chunk);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, "accepted invalid resume " + label);
        require(attempt.rows.size() == rs && attempt.rows_digest == rd &&
                attempt.pages.size() == ps && attempt.history.size() == hs,
                "refusal mutated state " + label);
        ++refused;
    };
    Words suffix(streams.begin() + long(c0), streams.end());
    Policy bad = base_id;
    bad.model_id = 1; expect_refuse("model_id", snap2048, bad, prefix2048, suffix);
    bad = base_id; bad.stream = 2; expect_refuse("stream", snap2048, bad, prefix2048, suffix);
    bad = base_id; bad.layer_group = 6; expect_refuse("group", snap2048, bad, prefix2048, suffix);
    bad = base_id; bad.limit = 2047; expect_refuse("limit_low", snap2048, bad, prefix2048, suffix);
    bad = base_id; bad.limit = 2049; expect_refuse("limit_high", snap2048, bad, prefix2048, suffix);
    bad = base_id; bad.mode = Mode::pow2; expect_refuse("mode_pow2", snap2048, bad, prefix2048, suffix);
    bad = base_id; bad.mode = Mode::qorder; expect_refuse("mode_qorder", snap2048, bad, prefix2048, suffix);
    bad = base_id; bad.rank = 1; expect_refuse("rank", snap2048, bad, prefix2048, suffix);
    Words wrong = prefix2048; wrong[0] ^= 1;
    expect_refuse("wrong_prefix", snap2048, base_id, wrong, suffix);
    expect_refuse("empty_prefix", snap2048, base_id, empty, suffix);
    Words short_prefix(prefix2048.begin(), prefix2048.end() - long(3 * D));
    expect_refuse("short_prefix", snap2048, base_id, short_prefix, suffix);
    expect_refuse("empty_chunk", snap2048, base_id, prefix2048, empty);
    Words mis(3 * D + 1, 0);
    expect_refuse("misaligned_chunk", snap2048, base_id, prefix2048, mis);
    expect_refuse("overlong_chunk", snap2048, base_id, prefix2048, streams);
    {
        Cache t = snap2048; t.pages[0].digest ^= 1;
        expect_refuse("stale_page_digest", t, base_id, prefix2048, suffix);
    }
    {
        Cache t = snap2048; t.pages.pop_back();
        expect_refuse("stale_page_count", t, base_id, prefix2048, suffix);
    }
    {
        Cache t = snap2048; t.pages.back().count -= 1;
        expect_refuse("stale_page_range", t, base_id, prefix2048, suffix);
    }
    {
        Cache t = snap2048; t.rows_digest ^= 1;
        expect_refuse("stale_state_digest", t, base_id, prefix2048, suffix);
    }
    {
        Cache t = snap2048; t.rows[0].key.codes[0] ^= 1;
        expect_refuse("stale_row", t, base_id, prefix2048, suffix);
    }
    {
        Cache t = snap2048; Cache br = snap2048;
        (void)append_chunk(br, base_id, prefix2048, suffix);
        t.pages = br.pages;
        expect_refuse("stale_page_alias", t, base_id, prefix2048, suffix);
    }
    {
        Cache ia = snap2048, ib = snap2048;
        Policy ib_id = base_id;
        ib_id.stream = 2;
        ib.owner = ib_id;
        auto ob = append_chunk(ib, ib_id, prefix2048, suffix);
        Diff db = compare_range(ob, base, 2048);
        require_equal(db, "identity B");
        require(ia.rows.size() == 2048 && ia.rows_digest == snap2048.rows_digest,
                "identity A mutated");
        auto oa = append_chunk(ia, base_id, prefix2048, suffix);
        Diff da = compare_range(oa, base, 2048);
        require_equal(da, "identity A");
        require(ia.rows_digest == ib.rows_digest, "identity digests differ");
        std::cout << "IDENTITIES refusals=" << refused
                  << " accepted=0 two_streams_independent=1 equal=1\n";
    }

    // Adverse controls.
    auto run_control = [&](const std::string &name, const Policy &id) {
        Cache c;
        c.owner = id;
        auto out = append_chunk(c, id, empty, streams);
        Diff d = compare_range(out, base, 0);
        std::cout << "CONTROL " << name << " first_row=" << d.first_row
                  << " first_sel=" << d.first_sel << " first_attn=" << d.first_attn
                  << " row_diffs=" << d.row_n << " sel_diffs=" << d.sel_n
                  << " attn_diffs=" << d.attn_n << "\n";
        return d;
    };
    {
        Policy id = base_id; id.limit = 2047;
        Diff d = run_control("limit2047", id);
        require(d.first_row == -1 && d.first_sel == 2047 && d.row_n == 0, "limit2047 control");
    }
    {
        Policy id = base_id; id.limit = 2049;
        Diff d = run_control("limit2049", id);
        require(d.first_row == -1 && d.first_sel == 2048 && d.row_n == 0, "limit2049 control");
    }
    {
        Policy id = base_id; id.mode = Mode::pow2;
        Diff d = run_control("pow2", id);
        require(d.first_row == 0 && d.row_n > 0, "pow2 control");
    }
    {
        Policy id = base_id; id.mode = Mode::qorder;
        Diff d = run_control("qorder", id);
        require(d.first_row == 0 && d.row_n > 0, "qorder control");
    }

    // Distinct ranks: replicated rows, rank partial scores, rank partial wo.
    {
        std::vector<Cache> rc(RANKS);
        for (unsigned r = 0; r < RANKS; ++r) {
            rc[r].owner = base_id;
            rc[r].owner.rank = r;
        }
        bool partial_distinct = false;
        for (size_t t = 0; t < T; ++t) {
            Words x_words(streams.begin() + long(t * 3 * D),
                          streams.begin() + long((t + 1) * 3 * D));
            Words input = read_norm(m, x_words);
            std::vector<F> partials;
            std::vector<ProjRank> prs;
            for (unsigned r = 0; r < RANKS; ++r) {
                ProjRank pr = compute_rank(m, input, base_id.mode, r);
                push_computed(rc[r], x_words, pr.row, pr.dec);
                partials.push_back(partial_scores(rc[r], pr.iq, pr.weights, pr.icount, t));
                prs.push_back(std::move(pr));
            }
            for (unsigned r = 1; r < RANKS; ++r) {
                require(std::memcmp(&rc[0].rows[t], &rc[r].rows[t], sizeof(Row)) == 0,
                        "rank row mismatch");
            }
            if (std::memcmp(partials[0].data(), partials[1].data(),
                            partials[0].size() * sizeof(float)) != 0)
                partial_distinct = true;
            F scores = combine_scores(partials);
            auto ids = select_prefix(scores, base_id.limit);
            validate_selection(scores, ids, base_id.limit);
            TokenOut to;
            to.row = rc[0].rows[t];
            to.ids.reserve(ids.size());
            for (uint32_t v : ids) to.ids.push_back(uint16_t(v));
            if (is_checkpoint(t)) {
                F y(D, 0.f);
                for (unsigned r = 0; r < RANKS; ++r) {
                    F p = attn_wo_partial(m, prs[r].q, prs[r].hstart, prs[r].hcount,
                                          rc[r].dec, ids);
                    for (unsigned i = 0; i < D; ++i) y[i] += p[i];
                }
                to.attn = rounded(y);
                to.has_attn = true;
            }
            Diff d;
            compare_token(to, base[t], t, d);
            require_equal(d, "rank token " + std::to_string(t));
        }
        for (unsigned r = 0; r < RANKS; ++r) {
            validate_state(rc[r]);
            require(rc[r].rows_digest == rc[0].rows_digest &&
                    rc[r].history == rc[0].history && rc[r].pages.size() == rc[0].pages.size(),
                    "rank replicated state");
        }
        require(partial_distinct, "rank partials not distinct");
        std::cout << "RANKS split_h=2/1/1 split_idx=2/1/1 replicated_rows_equal=1 "
                     "partial_combine_equal=1 rank_partials_distinct=1 rank_resume_refused=1\n";
    }

    // Direct policy probes: scale/code and exact current inclusion at 2049 rows.
    {
        Words zero(I, 0);
        Block zb = encode_block(zero.data(), Mode::linear);
        require(zb.scale == 1.f, "zero scale");
        for (unsigned i = 0; i < I; ++i) require(zb.codes[i] == 0, "zero code");
        Words probe(I, 0);
        probe[0] = bf16_checked(448.f);
        probe[1] = bf16_checked(1.0625f);
        probe[2] = bf16_checked(-1.1875f);
        probe[3] = bf16_checked(1.f / 1024.f);
        probe[4] = bf16_checked(3.f / 1024.f);
        Block pb = encode_block(probe.data(), Mode::linear);
        require(pb.scale == 1.f && pb.codes[0] == 126 && pb.codes[1] == 56 &&
                pb.codes[2] == 186 && pb.codes[3] == 0 && pb.codes[4] == 2, "e4m3 probe");
        F tie(2049, 0.f);
        auto p1 = select_prefix(tie, 2048);
        validate_selection(tie, p1, 2048);
        require(p1.size() == 2048 && p1.back() == 2047, "tie current exclusion");
        F high(2049, 0.f);
        high.back() = 1.f;
        auto p2 = select_prefix(high, 2048);
        validate_selection(high, p2, 2048);
        require(p2.size() == 2048 && p2[2046] == 2046 && p2.back() == 2048,
                "current high inclusion");
        F low(2049, 1.f);
        low.back() = 0.f;
        auto p3 = select_prefix(low, 2048);
        validate_selection(low, p3, 2048);
        require(p3.size() == 2048 && p3.back() == 2047, "current low exclusion");
        std::cout << "SCALE zero_scale=1 e4m3_probe=ok\n";
        std::cout << "CURRENT_INCLUSION tie_excluded=1 high_included=1 low_excluded=1\n";
    }

    const unsigned long long global_pairs = (unsigned long long)T * (T + 1) / 2;
    const unsigned long long selected_row_bytes =
        (unsigned long long)selected_total * sizeof(Row);
    const unsigned long long native_1m_rows = 1048576ULL * 660ULL;
    std::cout << "PRESSURE rows_bytes=" << full.rows.size() * sizeof(Row)
              << " pages=" << full.pages.size() << " selected_total=" << selected_total
              << " selected_row_bytes=" << selected_row_bytes
              << " global_scan_pairs=" << global_pairs
              << " topk_ids_bytes_per_token=" << LIMIT * 4
              << " native_1M_row_bytes=" << native_1m_rows << "\n";
}

} // namespace d246

int main(int argc, char **argv) try {
    d246::require(argc == 2 && std::fegetround() == FE_TONEAREST, "args/rounding");
    d246::init_mag();
    const std::string mode = argv[1];
    if (mode == "contract") {
        d246::contract_mode();
        return 2;
    }
    if (mode != "compare") throw std::runtime_error("explicit mode required");
    d246::compare_mode();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
