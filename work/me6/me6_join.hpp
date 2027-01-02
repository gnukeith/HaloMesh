#pragma once
// ME6 bridge: ME2's layer-0 `normed` -> A120's per-head `Projected` inputs.
//
// Host fixture only.  M's loader is used unchanged for the published geometry,
// ME2's read_norm unchanged for the input, and A120's gdp_fixture::candidate
// unchanged for the consumer.  This lane adds exactly three missing operators:
//   1. the fused `wqkv_gate` row layout (wq;wk;wv;wo_gate) and its projection,
//   2. the fused `w_decay_beta` layout (w_decay;w_beta) and its projection,
//   3. the native-to-packed per-head conversion, plus the fused conv1d channel
//      rearrangement q;k;v into A120's per-head 704x4 taps.
// It never applies the convolution: A120's recurrence owns it.
#include "gdp.hpp"
#include "hm_ml5_loader.h"
#include "me2_read.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace me6 {

using Word = std::uint16_t;

struct Cfg {
    // ---- declared alternates -------------------------------------------
    bool fma = false;           // A1 alternate: fused multiply-add accumulation
    bool taps_reverse = false;  // A3 alternate: published kernel index 0 is newest
    // ---- test-only mutants, never in the engine -------------------------
    bool head_offby_one = false;     // local head li packs the rows of li+1 (cyclic)
    bool slot_reverse = false;       // packed K/V use slot slots-1-s
    bool conv_slot_reverse = false;  // conv channels use slot slots-1-s
    bool decay_beta_swap = false;    // fused buffer built as w_beta;w_decay
    bool stale_stream = false;       // position p is projected from normed[p-1]
    bool ties_away = false;          // bf16 ties away at the projection output
    bool guard = true;               // identity binding; stale_stream bypasses it
};

// ---------------------------------------------------------------- fixture
struct Tensor {
    std::string name;
    std::uint32_t rows = 0, cols = 0;
    bool sparse = false;
    std::vector<Word> dense;         // rows*cols when dense
    std::vector<std::uint32_t> off;  // rows+1 offsets when sparse
    std::vector<std::uint32_t> col;
    std::vector<Word> word;
};

struct Fixture {
    std::vector<Word> streams;  // [T][R][D]
    std::vector<Word> glue;     // read_logit [R] then attention_norm [D]
    std::vector<Tensor> tensors;
    const Tensor &find(const std::string &name) const {
        for (const Tensor &t : tensors)
            if (t.name == name) return t;
        throw std::runtime_error("fixture has no tensor " + name);
    }
    std::uint32_t index_of(const std::string &name) const {
        for (std::uint32_t i = 0; i < tensors.size(); ++i)
            if (tensors[i].name == name) return i;
        throw std::runtime_error("fixture has no tensor " + name);
    }
};

class Reader {
public:
    explicit Reader(std::vector<unsigned char> b) : b_(std::move(b)) {}
    std::uint32_t u32() {
        need(4);
        std::uint32_t v;
        std::memcpy(&v, b_.data() + p_, 4);
        p_ += 4;
        return v;
    }
    std::uint64_t u64() {
        need(8);
        std::uint64_t v;
        std::memcpy(&v, b_.data() + p_, 8);
        p_ += 8;
        return v;
    }
    std::uint16_t u16() {
        need(2);
        std::uint16_t v;
        std::memcpy(&v, b_.data() + p_, 2);
        p_ += 2;
        return v;
    }
    std::string str(std::uint32_t n) {
        need(n);
        std::string s(b_.begin() + long(p_), b_.begin() + long(p_) + n);
        p_ += n;
        return s;
    }
    bool at_end() const { return p_ == b_.size(); }

private:
    void need(std::size_t n) const {
        if (b_.size() - p_ < n) throw std::runtime_error("fixture truncated");
    }
    std::vector<unsigned char> b_;  // owned: the caller's buffer may be a temporary
    std::size_t p_ = 0;
};

inline std::vector<unsigned char> read_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    in.seekg(0, std::ios::end);
    const auto n = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<unsigned char> b(n);
    in.read(reinterpret_cast<char *>(b.data()), std::streamsize(n));
    if (static_cast<std::size_t>(in.gcount()) != n) throw std::runtime_error("short read " + path);
    return b;
}

inline std::vector<Word> read_words(const std::string &path) {
    const auto b = read_file(path);
    if (b.size() % 2) throw std::runtime_error("odd word file " + path);
    std::vector<Word> w(b.size() / 2);
    if (!w.empty()) std::memcpy(w.data(), b.data(), b.size());
    return w;
}

constexpr std::uint32_t kFixtureMagic = 0x3636454Du;  // "ME66"

inline Fixture load_fixture(const std::string &dir, std::uint32_t residuals, std::uint32_t dim) {
    Fixture fx;
    fx.streams = read_words(dir + "/streams.bin");
    fx.glue = read_words(dir + "/glue.bin");
    if (fx.streams.empty() || fx.streams.size() % (residuals * dim))
        throw std::runtime_error("stream blob geometry");
    if (fx.glue.size() != residuals + dim) throw std::runtime_error("glue blob geometry");
    Reader r(read_file(dir + "/tensors.bin"));
    if (r.u32() != kFixtureMagic) throw std::runtime_error("fixture magic");
    const std::uint32_t n = r.u32();
    if (!n || n > 64) throw std::runtime_error("fixture tensor count");
    for (std::uint32_t i = 0; i < n; ++i) {
        Tensor t;
        const std::uint32_t len = r.u32();
        if (!len || len > 128) throw std::runtime_error("fixture name length");
        t.name = r.str(len);
        t.sparse = r.u32() != 0;
        t.rows = r.u32();
        t.cols = r.u32();
        if (!t.rows || !t.cols || t.rows > (1u << 20) || t.cols > (1u << 16))
            throw std::runtime_error("fixture tensor geometry " + t.name);
        if (t.sparse) {
            t.off.resize(std::size_t(t.rows) + 1);
            for (std::uint32_t row = 0; row < t.rows; ++row) {
                t.off[row] = std::uint32_t(t.col.size());
                const std::uint32_t k = r.u32();
                if (k > t.cols) throw std::runtime_error("fixture row support " + t.name);
                for (std::uint32_t j = 0; j < k; ++j) {
                    const std::uint32_t c = r.u32();
                    if (c >= t.cols) throw std::runtime_error("fixture column " + t.name);
                    t.col.push_back(c);
                    t.word.push_back(r.u16());
                }
            }
            t.off[t.rows] = std::uint32_t(t.col.size());
        } else {
            t.dense.resize(std::size_t(t.rows) * t.cols);
            for (auto &w : t.dense) w = r.u16();
        }
        fx.tensors.push_back(std::move(t));
    }
    if (!r.at_end()) throw std::runtime_error("fixture trailing bytes");
    return fx;
}

// --------------------------------------------------------------- geometry
struct SpanInfo {
    std::string name;
    std::uint32_t tensor = 0, rank = 0, rows = 0, cols = 0, lrows = 0, lcols = 0;
    std::uint32_t row0 = 0, head_first = 0, head_count = 0;
};

struct TensorSpans {
    std::string name;
    std::uint32_t rows = 0, cols = 0, heads = 0, head_dim = 0, unit = 0;
    std::vector<SpanInfo> by_rank;
};

struct RankGeom {
    std::uint32_t head_first = 0, head_count = 0;
    std::uint32_t q_base = 0, k_base = 0, v_base = 0, g_base = 0, qkv_rows = 0;
    std::uint32_t d_base = 0, b_base = 0, db_rows = 0;
    std::uint32_t qc_base = 0, kc_base = 0, vc_base = 0, conv_rows = 0;
};

struct Geometry {
    std::uint32_t dim = 0, heads = 0, qk_dim = 0, v_dim = 0, slots = 0, conv_k = 0;
    std::uint32_t ranks = 0, channels = 0;
    std::vector<RankGeom> rank;
    TensorSpans wq, wk, wv, gate, decay, beta, qconv, kconv, vconv, onorm, alog, dtbias;
};

inline TensorSpans collect(const hml5::Loader &l, hml5::OpKind op, std::uint32_t ranks) {
    using namespace hml5;
    TensorSpans ts;
    for (const Span &s : l.spans) {
        if (s.op != op) continue;
        const std::string_view name = l.tensor_name(s.tensor);
        if (name.substr(0, 9) != "layers.0.") continue;
        SpanInfo i;
        i.name = std::string(name);
        i.tensor = s.tensor;
        i.rank = s.rank;
        i.rows = s.shape[0];
        i.cols = s.ndim > 1 ? s.shape[1] : 1;
        i.lrows = s.lshape[0];
        i.lcols = s.ndim > 1 ? s.lshape[1] : 1;
        i.row0 = s.start[0];
        i.head_first = s.head_first;
        i.head_count = s.head_count;
        if (s.split_axis != 1 || s.dtype != DT_BF16 || s.ndim == 0 || s.ndim > 2)
            throw std::runtime_error("unexpected ownership/dtype for " + i.name);
        if (!ts.name.empty() && (ts.name != i.name || ts.rows != i.rows || ts.cols != i.cols ||
                                 ts.heads != s.n_heads || ts.head_dim != s.head_dim))
            throw std::runtime_error("inconsistent published geometry for " + i.name);
        ts.name = i.name;
        ts.rows = i.rows;
        ts.cols = i.cols;
        ts.heads = s.n_heads;
        ts.head_dim = s.head_dim;
        ts.by_rank.push_back(i);
    }
    if (ts.by_rank.size() != ranks || !ts.heads || ts.rows % ts.heads)
        throw std::runtime_error("span count or head structure for " + ts.name);
    ts.unit = ts.rows / ts.heads;
    for (std::uint32_t r = 0; r < ranks; ++r) {
        const SpanInfo &i = ts.by_rank[r];
        if (i.rank != r || i.lrows != i.head_count * ts.unit || i.row0 != i.head_first * ts.unit ||
            i.lcols != ts.cols || i.head_count == 0)
            throw std::runtime_error("inconsistent rank slice for " + ts.name);
    }
    return ts;
}

// Derived from the loader's own spans.  The only hardcoded order is the
// published stacking order, which official-model.txt pins.
inline Geometry derive_geometry(const hml5::Loader &l) {
    using namespace hml5;
    Geometry g;
    g.ranks = l.census.ranks;
    if (g.ranks == 0 || g.ranks > 8) throw std::runtime_error("rank count");
    g.wq = collect(l, OP_GDP_WQ, g.ranks);
    g.wk = collect(l, OP_GDP_WK, g.ranks);
    g.wv = collect(l, OP_GDP_WV, g.ranks);
    g.gate = collect(l, OP_GDP_WO_GATE, g.ranks);
    g.decay = collect(l, OP_GDP_W_DECAY, g.ranks);
    g.beta = collect(l, OP_GDP_W_BETA, g.ranks);
    g.qconv = collect(l, OP_GDP_Q_CONV, g.ranks);
    g.kconv = collect(l, OP_GDP_K_CONV, g.ranks);
    g.vconv = collect(l, OP_GDP_V_CONV, g.ranks);
    g.onorm = collect(l, OP_GDP_O_NORM, g.ranks);
    g.alog = collect(l, OP_GDP_A_LOG, g.ranks);
    g.dtbias = collect(l, OP_GDP_DT_BIAS, g.ranks);

    g.dim = g.wq.cols;
    g.heads = g.wq.heads;
    g.qk_dim = g.wq.head_dim;
    g.v_dim = g.wv.head_dim;
    g.conv_k = g.qconv.cols;
    if (g.qk_dim == 0 || g.wq.unit != g.qk_dim || g.wk.unit % g.qk_dim)
        throw std::runtime_error("q/k unit geometry");
    g.slots = g.wk.unit / g.qk_dim;
    if (g.slots == 0 || g.v_dim == 0 || g.wv.unit != g.slots * g.v_dim ||
        g.gate.unit != g.v_dim || g.beta.unit != g.slots || g.decay.unit != 1 ||
        g.qconv.unit != g.qk_dim || g.kconv.unit != g.slots * g.qk_dim ||
        g.vconv.unit != g.slots * g.v_dim || g.onorm.unit != g.v_dim || g.alog.unit != 1 ||
        g.dtbias.unit != 1)
        throw std::runtime_error("gdp unit geometry");
    for (const TensorSpans *t : {&g.wq, &g.wk, &g.wv, &g.gate, &g.decay, &g.beta})
        if (t->cols != g.dim || t->heads != g.heads) throw std::runtime_error("width " + t->name);
    for (const TensorSpans *t : {&g.qconv, &g.kconv, &g.vconv})
        if (t->cols != g.conv_k || t->heads != g.heads) throw std::runtime_error("conv " + t->name);
    if (g.onorm.rows != g.heads * g.v_dim || g.alog.rows != g.heads || g.dtbias.rows != g.heads)
        throw std::runtime_error("gdp parameter geometry");
    g.channels = g.qk_dim + g.slots * (g.qk_dim + g.v_dim);

    // The published geometry must be the one A120's fixture compiles for.
    if (g.qk_dim != gdp_fixture::K || g.v_dim != gdp_fixture::V || g.slots != gdp_fixture::slots ||
        g.channels != gdp_fixture::C || g.conv_k != 4)
        throw std::runtime_error("published geometry does not match the A120 fixture");

    std::uint32_t cursor = 0;
    for (std::uint32_t r = 0; r < g.ranks; ++r) {
        RankGeom rg;
        rg.head_first = g.wq.by_rank[r].head_first;
        rg.head_count = g.wq.by_rank[r].head_count;
        for (const TensorSpans *t : {&g.wk, &g.wv, &g.gate, &g.decay, &g.beta, &g.qconv, &g.kconv,
                                     &g.vconv, &g.onorm, &g.alog, &g.dtbias}) {
            const SpanInfo &i = t->by_rank[r];
            if (i.head_first != rg.head_first || i.head_count != rg.head_count)
                throw std::runtime_error("head ranges disagree for " + t->name);
        }
        if (rg.head_first != cursor) throw std::runtime_error("head ranges are not contiguous");
        cursor += rg.head_count;
        rg.q_base = 0;
        rg.k_base = g.wq.by_rank[r].lrows;
        rg.v_base = rg.k_base + g.wk.by_rank[r].lrows;
        rg.g_base = rg.v_base + g.wv.by_rank[r].lrows;
        rg.qkv_rows = rg.g_base + g.gate.by_rank[r].lrows;
        rg.d_base = 0;
        rg.b_base = g.decay.by_rank[r].lrows;
        rg.db_rows = rg.b_base + g.beta.by_rank[r].lrows;
        rg.qc_base = 0;
        rg.kc_base = g.qconv.by_rank[r].lrows;
        rg.vc_base = rg.kc_base + g.kconv.by_rank[r].lrows;
        rg.conv_rows = rg.vc_base + g.vconv.by_rank[r].lrows;
        g.rank.push_back(rg);
    }
    if (cursor != g.heads) throw std::runtime_error("head ranges do not cover every head");
    return g;
}

inline void validate_fixture(const Geometry &g, const Fixture &fx) {
    for (const TensorSpans *t : {&g.wq, &g.wk, &g.wv, &g.gate, &g.decay, &g.beta, &g.qconv,
                                 &g.kconv, &g.vconv, &g.onorm, &g.alog, &g.dtbias}) {
        const Tensor &ft = fx.find(t->name);
        if (ft.rows != t->rows || ft.cols != t->cols)
            throw std::runtime_error("fixture does not match the published shape of " + t->name);
    }
}

// ------------------------------------------------------------- arithmetic
inline void build_row(const Tensor &t, std::uint32_t row, std::uint32_t dim,
                      std::vector<Word> *buf) {
    if (t.cols != dim || row >= t.rows) throw std::runtime_error("row out of range " + t.name);
    if (!t.sparse) {
        buf->assign(t.dense.begin() + long(std::size_t(row) * dim),
                    t.dense.begin() + long(std::size_t(row) * dim + dim));
        return;
    }
    buf->assign(dim, 0);
    for (std::uint32_t j = t.off[row]; j < t.off[row + 1]; ++j) (*buf)[t.col[j]] = t.word[j];
}

// Declared A1: fp32 accumulation over increasing columns, no FMA, one bf16
// round-to-nearest-even at the output with NaN canonicalised (ME2 D5).
inline Word project_row(const Word *w, const Word *x, std::uint32_t dim, const Cfg &c) {
    float acc = 0.f;
    for (std::uint32_t j = 0; j < dim; ++j) {
        const float a = me2::expand(w[j]), b = me2::expand(x[j]);
        acc = c.fma ? std::fma(a, b, acc) : acc + a * b;
    }
    return c.ties_away ? me2::bf16_ties_away(acc) : me2::bf16_rne(acc);
}

inline std::uint64_t fnv(const void *data, std::size_t bytes,
                         std::uint64_t h = 1469598103934665603ull) {
    const unsigned char *p = static_cast<const unsigned char *>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline std::uint64_t tag_row(const Word *x, std::uint32_t n) {
    return fnv(x, std::size_t(n) * 2);
}

// ------------------------------------------------------------------- join
struct Record {
    std::uint32_t position = 0;
    std::uint64_t tag = 0;
    gdp_fixture::Projected projected;
};

struct Joined {
    Geometry geo;
    std::uint32_t tokens = 0;
    std::vector<Word> normed;                     // [T][D]
    std::vector<gdp_fixture::Params> params;       // [head]
    std::vector<std::vector<Record>> records;      // [token][head]
    std::vector<gdp_fixture::Values> last_output;  // [head]
    std::uint64_t steps = 0, steps_fnv = 0;
};

struct FusedRow {
    std::uint32_t tensor = 0, row = 0;
};

// Fused rank-local buffers, built by appending each rank slice in the published
// stacking order.  The bases the packer uses come from the loader geometry, so
// a wrong stacking order is observable.
struct FusedLayout {
    std::vector<FusedRow> qkv, db, conv;
};

inline FusedLayout build_fused(const Geometry &g, std::uint32_t r, const Fixture &fx,
                               const Cfg &c) {
    FusedLayout fl;
    const auto push = [&](std::vector<FusedRow> &out, const TensorSpans &ts) {
        const std::uint32_t ti = fx.index_of(ts.name);
        for (std::uint32_t i = 0; i < ts.by_rank[r].lrows; ++i)
            out.push_back({ti, ts.by_rank[r].row0 + i});
    };
    push(fl.qkv, g.wq);
    push(fl.qkv, g.wk);
    push(fl.qkv, g.wv);
    push(fl.qkv, g.gate);
    if (c.decay_beta_swap) {
        push(fl.db, g.beta);
        push(fl.db, g.decay);
    } else {
        push(fl.db, g.decay);
        push(fl.db, g.beta);
    }
    push(fl.conv, g.qconv);
    push(fl.conv, g.kconv);
    push(fl.conv, g.vconv);
    const RankGeom &rg = g.rank[r];
    if (fl.qkv.size() != rg.qkv_rows || fl.db.size() != rg.db_rows ||
        fl.conv.size() != rg.conv_rows)
        throw std::runtime_error("fused layout disagrees with the loader spans");
    return fl;
}

// kind 0 = Q, 1 = K, 2 = V.  These two functions are the whole native-to-packed
// conversion: the same (kind, slot, i) addresses a fused row and a fused conv
// channel on the native side and a packed channel on A120's side.
inline std::uint32_t packed_index(const Geometry &g, std::uint32_t kind, std::uint32_t slot,
                                  std::uint32_t i) {
    if (kind == 0) return i;
    if (kind == 1) return g.qk_dim + slot * g.qk_dim + i;
    return g.qk_dim + g.slots * g.qk_dim + slot * g.v_dim + i;
}

inline std::uint32_t fused_index(const Geometry &g, const RankGeom &rg, std::uint32_t li,
                                 std::uint32_t kind, std::uint32_t slot, std::uint32_t i,
                                 bool conv) {
    if (kind == 0) return (conv ? rg.qc_base : rg.q_base) + li * g.qk_dim + i;
    if (kind == 1)
        return (conv ? rg.kc_base : rg.k_base) + li * g.slots * g.qk_dim + slot * g.qk_dim + i;
    return (conv ? rg.vc_base : rg.v_base) + li * g.slots * g.v_dim + slot * g.v_dim + i;
}

inline Joined run(const hml5::Loader &l, const Fixture &fx, const Cfg &c) {
    Joined j;
    j.geo = derive_geometry(l);
    const Geometry &g = j.geo;
    validate_fixture(g, fx);
    const std::uint32_t R = l.spec.n_residuals;
    if (R != 3) throw std::runtime_error("residual stream count");
    j.tokens = std::uint32_t(fx.streams.size() / (R * g.dim));

    // --- ME2's operator, unchanged -------------------------------------
    me2::Glue glue;
    glue.read_name = "layers.0.attention_connection.reader.read_logit";
    glue.norm_name = "layers.0.attention_norm.weight";
    glue.read_logit.resize(R);
    glue.norm_weight.resize(g.dim);
    for (std::uint32_t i = 0; i < R; ++i) glue.read_logit[i] = me2::expand(fx.glue[i]);
    for (std::uint32_t i = 0; i < g.dim; ++i) glue.norm_weight[i] = me2::expand(fx.glue[R + i]);
    const me2::Cfg mc;  // ME2's declared contract, unchanged
    me2::read_norm(fx.streams, j.tokens, R, g.dim, glue, mc, &j.normed);

    j.params.resize(g.heads);
    j.last_output.resize(g.heads);
    j.records.assign(j.tokens, std::vector<Record>(g.heads));

    std::vector<Word> rowbuf(g.dim);
    for (std::uint32_t r = 0; r < g.ranks; ++r) {
        const RankGeom &rg = g.rank[r];
        const FusedLayout fl = build_fused(g, r, fx, c);

        // --- the two missing projections -------------------------------
        std::vector<Word> qkv(std::size_t(j.tokens) * rg.qkv_rows);
        std::vector<Word> db(std::size_t(j.tokens) * rg.db_rows);
        for (std::uint32_t f = 0; f < rg.qkv_rows; ++f) {
            build_row(fx.tensors[fl.qkv[f].tensor], fl.qkv[f].row, g.dim, &rowbuf);
            for (std::uint32_t t = 0; t < j.tokens; ++t)
                qkv[std::size_t(t) * rg.qkv_rows + f] =
                    project_row(rowbuf.data(), &j.normed[std::size_t(t) * g.dim], g.dim, c);
        }
        for (std::uint32_t f = 0; f < rg.db_rows; ++f) {
            build_row(fx.tensors[fl.db[f].tensor], fl.db[f].row, g.dim, &rowbuf);
            for (std::uint32_t t = 0; t < j.tokens; ++t)
                db[std::size_t(t) * rg.db_rows + f] =
                    project_row(rowbuf.data(), &j.normed[std::size_t(t) * g.dim], g.dim, c);
        }

        // --- fused conv1d channels, rank-local -------------------------
        std::vector<Word> conv(std::size_t(rg.conv_rows) * g.conv_k);
        for (std::uint32_t ch = 0; ch < rg.conv_rows; ++ch) {
            build_row(fx.tensors[fl.conv[ch].tensor], fl.conv[ch].row, g.conv_k, &rowbuf);
            for (std::uint32_t k = 0; k < g.conv_k; ++k)
                conv[std::size_t(ch) * g.conv_k + k] =
                    rowbuf[c.taps_reverse ? g.conv_k - 1 - k : k];
        }

        // --- native to packed, per head --------------------------------
        for (std::uint32_t li = 0; li < rg.head_count; ++li) {
            const std::uint32_t head = rg.head_first + li;
            const std::uint32_t src = c.head_offby_one ? (li + 1) % rg.head_count : li;
            gdp_fixture::Params &p = j.params[head];
            for (std::uint32_t kind = 0; kind < 3; ++kind) {
                const std::uint32_t width = kind == 2 ? g.v_dim : g.qk_dim;
                const std::uint32_t nslots = kind == 0 ? 1 : g.slots;
                for (std::uint32_t s = 0; s < nslots; ++s) {
                    const std::uint32_t cs = c.conv_slot_reverse ? g.slots - 1 - s : s;
                    for (std::uint32_t i = 0; i < width; ++i) {
                        const std::uint32_t ch = fused_index(g, rg, src, kind, cs, i, true);
                        const std::uint32_t pc = packed_index(g, kind, s, i);
                        for (std::uint32_t k = 0; k < g.conv_k; ++k)
                            p.taps[pc][k] = conv[std::size_t(ch) * g.conv_k + k];
                    }
                }
            }
            const Tensor &on = fx.find(g.onorm.name);
            const Tensor &al = fx.find(g.alog.name);
            const Tensor &dt = fx.find(g.dtbias.name);
            for (std::uint32_t i = 0; i < g.v_dim; ++i)
                p.weight[i] = on.dense[std::size_t(g.onorm.by_rank[r].row0) + src * g.v_dim + i];
            p.log_a = al.dense[std::size_t(g.alog.by_rank[r].row0) + src];
            p.bias = dt.dense[std::size_t(g.dtbias.by_rank[r].row0) + src];

            for (std::uint32_t t = 0; t < j.tokens; ++t) {
                const std::uint32_t st = c.stale_stream && t > 0 ? t - 1 : t;
                Record &rec = j.records[t][head];
                rec.position = t;
                rec.tag = tag_row(&j.normed[std::size_t(st) * g.dim], g.dim);
                const Word *fq = &qkv[std::size_t(st) * rg.qkv_rows];
                const Word *fd = &db[std::size_t(st) * rg.db_rows];
                for (std::uint32_t kind = 0; kind < 3; ++kind) {
                    const std::uint32_t width = kind == 2 ? g.v_dim : g.qk_dim;
                    const std::uint32_t nslots = kind == 0 ? 1 : g.slots;
                    for (std::uint32_t s = 0; s < nslots; ++s) {
                        const std::uint32_t ps = c.slot_reverse ? g.slots - 1 - s : s;
                        for (std::uint32_t i = 0; i < width; ++i)
                            rec.projected.x[packed_index(g, kind, s, i)] =
                                fq[fused_index(g, rg, src, kind, ps, i, false)];
                    }
                }
                for (std::uint32_t i = 0; i < g.v_dim; ++i)
                    rec.projected.z[i] = fq[rg.g_base + src * g.v_dim + i];
                rec.projected.a = fd[rg.d_base + src];
                for (std::uint32_t s = 0; s < g.slots; ++s)
                    rec.projected.b[s] = fd[rg.b_base + src * g.slots + s];
            }
        }
    }

    // --- fail fast, before any state exists ----------------------------
    for (std::uint32_t t = 0; t < j.tokens; ++t) {
        const std::uint64_t want = tag_row(&j.normed[std::size_t(t) * g.dim], g.dim);
        for (std::uint32_t h = 0; h < g.heads; ++h) {
            const Record &rec = j.records[t][h];
            if (rec.position != t) throw std::runtime_error("identity: record position");
            if (c.guard && rec.tag != want)
                throw std::runtime_error("identity: record does not come from the declared stream row");
            const Word *w = rec.projected.x.data();
            for (std::uint32_t i = 0; i < g.channels; ++i)
                if (!std::isfinite(me2::expand(w[i])))
                    throw std::runtime_error("nonfinite packed channel at head " + std::to_string(h) +
                                             " position " + std::to_string(t));
            for (const Word v : rec.projected.z)
                if (!std::isfinite(me2::expand(v)))
                    throw std::runtime_error("nonfinite packed gate");
            for (const Word v : rec.projected.b)
                if (!std::isfinite(me2::expand(v)))
                    throw std::runtime_error("nonfinite packed beta");
            if (!std::isfinite(me2::expand(rec.projected.a)))
                throw std::runtime_error("nonfinite packed decay");
        }
    }

    // --- drive A120's recurrence, unchanged ---------------------------
    std::vector<gdp_fixture::State> state(g.heads);
    for (std::uint32_t p = 0; p < j.tokens; ++p)
        for (std::uint32_t h = 0; h < g.heads; ++h) {
            const gdp_fixture::Step step =
                gdp_fixture::candidate(j.params[h], j.records[p][h].projected, state[h], p);
            state[h] = step.state;
            j.last_output[h] = step.output;
            j.steps_fnv = fnv(&step, sizeof step, j.steps_fnv);
            ++j.steps;
        }
    return j;
}

}  // namespace me6
