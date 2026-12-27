#include "tp3_model.hpp"
#include "kernels.hpp"
#include "halomesh_safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>

namespace hm::tp3 {

namespace {

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    float e = std::exp(x);
    return e / (1.0f + e);
}

inline __m512 exp512_vec(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-87.0f);
    const __m512 hi = _mm512_set1_ps(88.0f);
    x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

inline __m512 load_bf16_f32x16(const uint16_t *p) {
    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    __m512i ext = _mm512_cvtepu16_epi32(raw);
    return _mm512_castsi512_ps(_mm512_slli_epi32(ext, 16));
}

inline void add_f32_inplace(float *dst, const float *src, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i,
                         _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

void rmsnorm_exact(const float *x, const uint16_t *w, float *y, int dim, double eps) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 64 <= dim; i += 64) {
        __m512 v0 = _mm512_loadu_ps(x + i);
        __m512 v1 = _mm512_loadu_ps(x + i + 16);
        __m512 v2 = _mm512_loadu_ps(x + i + 32);
        __m512 v3 = _mm512_loadu_ps(x + i + 48);
        s0 = _mm512_fmadd_ps(v0, v0, s0);
        s1 = _mm512_fmadd_ps(v1, v1, s1);
        s2 = _mm512_fmadd_ps(v2, v2, s2);
        s3 = _mm512_fmadd_ps(v3, v3, s3);
    }
    __m512 s = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
    for (; i + 16 <= dim; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        s = _mm512_fmadd_ps(v, v, s);
    }
    float ss = _mm512_reduce_add_ps(s);
    for (; i < dim; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / float(dim) + float(eps));
    __m512 vscale = _mm512_set1_ps(scale);
    i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m512 xx = _mm512_loadu_ps(x + i);
        __m512 ww = load_bf16_f32x16(w + i);
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(xx, vscale), ww));
    }
    for (; i < dim; ++i) y[i] = x[i] * scale * kernels::bf16_to_f32(w[i]);
}

void f32_to_bf16_row(const float *src, uint16_t *dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i b = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(src + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), b);
    }
    for (; i < n; ++i) dst[i] = kernels::f32_to_bf16(src[i]);
}

// Exact lossless inverse of pack_a_m12k2_bf16 for row-major BF16 AllGather-K.
void unpack_ap_m12k2_to_bf16(const uint32_t *ap, uint16_t *dst, int m, int k) {
    const int strips = (m + kernels::kPackM - 1) / kernels::kPackM;
    const int k_pairs = (k + 1) / 2;
    const size_t strip_stride = kernels::packed_a_strip_stride_u32(k);
    for (int s = 0; s < strips; ++s) {
        const int m0 = s * kernels::kPackM;
        const int rows = std::min(kernels::kPackM, m - m0);
        const uint32_t *ap_strip = ap + size_t(s) * strip_stride;
        for (int kp = 0; kp < k_pairs; ++kp) {
            const uint32_t *cell = ap_strip + size_t(kp) * size_t(kernels::kPackM);
            const int g0 = kp * 2;
            const int g1 = g0 + 1;
            for (int r = 0; r < rows; ++r) {
                const uint32_t pair = cell[r];
                uint16_t *row_dst = dst + size_t(m0 + r) * size_t(k);
                row_dst[g0] = uint16_t(pair & 0xffffu);
                if (g1 < k) row_dst[g1] = uint16_t(pair >> 16);
            }
        }
    }
}

void build_rope_tables(const d1::Config &cfg, int max_tokens, std::vector<float> &full_cos,
                       std::vector<float> &full_sin, std::vector<float> &sliding_cos,
                       std::vector<float> &sliding_sin) {
    const int half = cfg.head_dim / 2;
    const int full_angles = int(cfg.full_partial * cfg.head_dim) / 2;
    std::vector<double> full_inv(size_t(half), 0.0), slide_inv(size_t(half), 0.0);
    for (int i = 0; i < full_angles; ++i)
        full_inv[size_t(i)] = 1.0 / std::pow(cfg.full_theta, (2.0 * i) / cfg.head_dim);
    for (int i = 0; i < half; ++i)
        slide_inv[size_t(i)] = 1.0 / std::pow(cfg.sliding_theta, (2.0 * i) / cfg.head_dim);
    full_cos.resize(size_t(max_tokens) * size_t(half));
    full_sin.resize(size_t(max_tokens) * size_t(half));
    sliding_cos.resize(size_t(max_tokens) * size_t(half));
    sliding_sin.resize(size_t(max_tokens) * size_t(half));
    for (int pos = 0; pos < max_tokens; ++pos) {
        for (int i = 0; i < half; ++i) {
            const double ff = double(pos) * full_inv[size_t(i)];
            full_cos[size_t(pos) * size_t(half) + size_t(i)] = float(std::cos(ff));
            full_sin[size_t(pos) * size_t(half) + size_t(i)] = float(std::sin(ff));
            const double sf = double(pos) * slide_inv[size_t(i)];
            sliding_cos[size_t(pos) * size_t(half) + size_t(i)] = float(std::cos(sf));
            sliding_sin[size_t(pos) * size_t(half) + size_t(i)] = float(std::sin(sf));
        }
    }
}

void apply_rope_exact(float *x, int pos, bool full, int head_dim, const std::vector<float> &fc,
                      const std::vector<float> &fs, const std::vector<float> &sc,
                      const std::vector<float> &ss) {
    const int half = head_dim / 2;
    const float *cs = (full ? fc.data() : sc.data()) + size_t(pos) * size_t(half);
    const float *sn = (full ? fs.data() : ss.data()) + size_t(pos) * size_t(half);
    int i = 0;
    for (; i + 16 <= half; i += 16) {
        __m512 x0 = _mm512_loadu_ps(x + i);
        __m512 x1 = _mm512_loadu_ps(x + i + half);
        __m512 c = _mm512_loadu_ps(cs + i);
        __m512 s = _mm512_loadu_ps(sn + i);
        _mm512_storeu_ps(x + i, _mm512_fnmadd_ps(x1, s, _mm512_mul_ps(x0, c)));
        _mm512_storeu_ps(x + i + half, _mm512_fmadd_ps(x0, s, _mm512_mul_ps(x1, c)));
    }
    for (; i < half; ++i) {
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * cs[i] - x1 * sn[i];
        x[i + half] = x1 * cs[i] + x0 * sn[i];
    }
}

// Per-head Q.K dot matching model.cpp::dot4_hd128 bit-for-bit when hd==128 (and deterministic for
// general head_dim). Independent of how heads are grouped across TP3 ranks.
inline float dot_head_exact(const float *q, const float *k, int hd) {
    if (hd % 32 == 0) {
        __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
        for (int i = 0; i < hd; i += 32) {
            a = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), _mm512_loadu_ps(k + i), a);
            b = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16), _mm512_loadu_ps(k + i + 16), b);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
    }
    float acc = 0.0f;
    for (int i = 0; i < hd; ++i) acc += q[i] * k[i];
    return acc;
}

inline void softmax_gate_row(float *sc, int nk, float gate, bool &bad) {
    float mx = -INFINITY;
    for (int j = 0; j < nk; ++j) mx = std::max(mx, sc[j]);
    __m512 sumv = _mm512_setzero_ps();
    __m512 vmax = _mm512_set1_ps(mx);
    int j = 0;
    for (; j + 16 <= nk; j += 16) {
        __m512 e = exp512_vec(_mm512_sub_ps(_mm512_loadu_ps(sc + j), vmax));
        _mm512_storeu_ps(sc + j, e);
        sumv = _mm512_add_ps(sumv, e);
    }
    float sum = _mm512_reduce_add_ps(sumv);
    for (; j < nk; ++j) {
        sc[j] = std::exp(sc[j] - mx);
        sum += sc[j];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
        bad = true;
        return;
    }
    const float mult = (1.0f / sum) * gate;
    __m512 vmult = _mm512_set1_ps(mult);
    j = 0;
    for (; j + 16 <= nk; j += 16) {
        _mm512_storeu_ps(sc + j, _mm512_mul_ps(_mm512_loadu_ps(sc + j), vmult));
    }
    for (; j < nk; ++j) sc[j] *= mult;
}

inline void v_weighted_sum_exact(const float *sc, const int *keys, int nk, const float *v_head,
                                 int hd, float *out) {
    if (hd % 64 == 0) {
        for (int off = 0; off < hd; off += 64) {
            __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(),
                   o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
            for (int j = 0; j < nk; ++j) {
                const float *vv = v_head + size_t(keys[j]) * size_t(hd) + size_t(off);
                __m512 p = _mm512_set1_ps(sc[j]);
                o0 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vv + 0), o0);
                o1 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vv + 16), o1);
                o2 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vv + 32), o2);
                o3 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vv + 48), o3);
            }
            _mm512_storeu_ps(out + off + 0, o0);
            _mm512_storeu_ps(out + off + 16, o1);
            _mm512_storeu_ps(out + off + 32, o2);
            _mm512_storeu_ps(out + off + 48, o3);
        }
        return;
    }
    std::fill_n(out, size_t(hd), 0.0f);
    for (int j = 0; j < nk; ++j) {
        const float w = sc[j];
        const float *vv = v_head + size_t(keys[j]) * size_t(hd);
        for (int i = 0; i < hd; ++i) out[i] += w * vv[i];
    }
}

void balanced_split3(int total, int align, int out[kWorldSize]) {
    if (align > 1 && total >= 3 * align && (total % align) == 0) {
        const int blocks = total / align;
        const int base = blocks / 3;
        const int rem = blocks % 3;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            out[r] = (base + (int(r) < rem ? 1 : 0)) * align;
        }
        return;
    }
    const int base = total / 3;
    const int rem = total % 3;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        out[r] = base + (int(r) < rem ? 1 : 0);
    }
}

bool all_zero3(const int a[kWorldSize]) { return a[0] == 0 && a[1] == 0 && a[2] == 0; }

bool valid_geometry(const d1::Config &cfg) {
    return d1::valid_parameters(cfg) && cfg.hidden > 0 && cfg.hidden <= (INT32_MAX - 32) / 4 &&
           cfg.intermediate > 0 && cfg.intermediate <= INT32_MAX - 32 &&
           cfg.layers > 0 && cfg.layer_types.size() == size_t(cfg.layers) &&
           cfg.heads >= 3 && cfg.kv_heads > 0 && cfg.head_dim >= 2 && !(cfg.head_dim & 1) &&
           cfg.heads % cfg.kv_heads == 0 && cfg.hidden == int64_t(cfg.heads) * cfg.head_dim &&
           cfg.conv_l_cache >= 1 &&
           std::all_of(cfg.layer_types.begin(), cfg.layer_types.end(), [](d1::LayerType t) {
               return t == d1::LayerType::Conv || t == d1::LayerType::Full || t == d1::LayerType::Sliding;
           });
}

bool valid_norms(const RawLayerWeights &w, const d1::Config &cfg) {
    const size_t h = size_t(cfg.hidden), hd = size_t(cfg.head_dim);
    return w.op_norm.size() == h && w.post_op_norm.size() == h && w.ffn_norm.size() == h &&
           w.post_ffn_norm.size() == h && (w.type == d1::LayerType::Conv ||
                                         (w.q_norm.size() == hd && w.k_norm.size() == hd));
}

// Rows are ordered by token ID, so each contiguous vocabulary shard contributes
// one disjoint span. Include IDs to detect conflicting requests before using a row.
template <typename T>
struct EmbeddingRows {
    std::vector<int> ids;
    std::vector<T> rows;
    static constexpr size_t header = sizeof(uint32_t) / sizeof(T);

    Tp3Status gather(const Tp3ShardPlan &plan, uint32_t rank, size_t hidden,
                     const std::vector<uint16_t> &local, Tp3CollectiveTag tag,
                     Tp3Transport &transport, std::chrono::steady_clock::time_point deadline,
                     std::string &err) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        const size_t stride = hidden + header;
        size_t offsets[kWorldSize], bytes[kWorldSize];
        size_t elements = ids.size() * stride;
        tag.rows = uint32_t(ids.size());
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            auto begin = std::lower_bound(ids.begin(), ids.end(), plan.vocab_begin[r]);
            auto end = std::lower_bound(begin, ids.end(), plan.vocab_begin[r] + plan.vocab_count[r]);
            tag.rank_cols[r] = uint32_t(end - begin);
            if (begin == end) {
                // Keep an empty rank's completion observable with a single word.
                offsets[r] = elements * sizeof(T);
                bytes[r] = sizeof(uint32_t);
                elements += header;
            } else {
                offsets[r] = size_t(begin - ids.begin()) * stride * sizeof(T);
                bytes[r] = size_t(end - begin) * stride * sizeof(T);
            }
        }
        const size_t first = offsets[rank] / (stride * sizeof(T));
        std::vector<T> send(bytes[rank] / sizeof(T));
        if (!tag.rank_cols[rank]) {
            const uint32_t marker = UINT32_MAX - rank;
            std::memcpy(send.data(), &marker, sizeof(marker));
        }
        for (size_t i = 0; i < tag.rank_cols[rank]; ++i) {
            const uint32_t id = uint32_t(ids[first + i]);
            auto *dst = send.data() + i * stride;
            std::memcpy(dst, &id, sizeof(id));
            const auto *src = local.data() + size_t(id - plan.vocab_begin[rank]) * hidden;
            if constexpr (std::is_same_v<T, float>)
                std::transform(src, src + hidden, dst + header, kernels::bf16_to_f32);
            else
                std::copy_n(src, hidden, dst + header);
        }
        rows.resize(elements);
        auto st = transport.allgather_bytes(rank, tag, offsets, bytes, send.data(), rows.data(),
                                            deadline, err);
        if (st != Tp3Status::Ok) return st;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            if (tag.rank_cols[r]) continue;
            uint32_t marker;
            std::memcpy(&marker, rows.data() + offsets[r] / sizeof(T), sizeof(marker));
            if (marker != UINT32_MAX - r) {
                err = "missing or corrupt empty vocabulary shard";
                return Tp3Status::SequenceMismatch;
            }
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            uint32_t id;
            std::memcpy(&id, rows.data() + i * stride, sizeof(id));
            if (id != uint32_t(ids[i])) {
                err = "inconsistent TP3 embedding token IDs";
                return Tp3Status::SequenceMismatch;
            }
        }
        return Tp3Status::Ok;
    }

    const T *lookup(int id, size_t hidden) const {
        const auto it = std::lower_bound(ids.begin(), ids.end(), id);
        return rows.data() + size_t(it - ids.begin()) * (hidden + header) + header;
    }
};

struct EmbeddingBatch {
    EmbeddingRows<uint16_t> inputs;
    EmbeddingRows<float> outputs;

    void add(const std::vector<int> &tokens, const std::vector<int> &options) {
        inputs.ids.insert(inputs.ids.end(), tokens.begin(), tokens.end());
        outputs.ids.insert(outputs.ids.end(), options.begin(), options.end());
    }

    Tp3Status gather(const Tp3ShardPlan &plan, uint32_t rank, size_t hidden,
                     const std::vector<uint16_t> &local, uint64_t epoch, uint32_t &seq,
                     Tp3Transport &transport, std::chrono::steady_clock::time_point deadline,
                     std::string &err) {
        // The stock protocol requires an input/output pair. Expand only the selected
        // tied output rows, exactly as the unsharded logit dot product does.
        Tp3CollectiveTag tag{};
        tag.epoch = epoch;
        tag.seq = seq++;
        tag.layer_idx = UINT32_MAX;
        auto st = inputs.gather(plan, rank, hidden, local, tag, transport, deadline, err);
        if (st != Tp3Status::Ok) return st;
        tag.seq = seq++;
        tag.phase = Tp3ExchangePhase::OutputColAllGatherFp32;
        tag.wire_dtype = Tp3WireDtype::Fp32;
        return outputs.gather(plan, rank, hidden, local, tag, transport, deadline, err);
    }

    const uint16_t *lookup(int id, size_t hidden, const std::vector<uint16_t> &local) const {
        return inputs.ids.empty() ? local.data() + size_t(id) * hidden : inputs.lookup(id, hidden);
    }

    template <typename T>
    static float dot(const float *x, const T *row, int hidden) {
        auto weight = [&](int i) {
            if constexpr (std::is_same_v<T, float>) return row[i];
            else return kernels::bf16_to_f32(row[i]);
        };
        // Keep the full-width reduction in order and the scalar tail fused.
        // Otherwise compiler loop versioning changes rounding for short rows.
        float sum = 0.0f;
        const int end = hidden - hidden % 8;
        for (int i = 0; i < end; ++i) sum += x[i] * weight(i);
        for (int i = end; i < hidden; ++i) sum = std::fma(x[i], weight(i), sum);
        return sum;
    }

    float logit(int id, const float *x, int hidden, const std::vector<uint16_t> &local) const {
        return outputs.ids.empty() ? dot(x, local.data() + size_t(id) * hidden, hidden)
                                   : dot(x, outputs.lookup(id, hidden), hidden);
    }
};

bool has_pruned_tail_cfg(const d1::Config &cfg) {
    return cfg.layers >= 2 && cfg.layer_types[size_t(cfg.layers - 1)] == d1::LayerType::Conv &&
           cfg.layer_types[size_t(cfg.layers - 2)] == d1::LayerType::Full;
}

} // namespace

d1::Config make_d1_2b_config() {
    d1::Config c;
    c.hidden = 2048;
    c.intermediate = 7680;
    c.vocab = 128000;
    c.layers = 24;
    c.heads = 16;
    c.kv_heads = 4;
    c.head_dim = 128;
    c.sliding_window = 256;
    c.conv_l_cache = 7;
    c.d1_set_size = 16;
    c.norm_eps = 1e-5;
    c.temp = 1.0;
    c.full_theta = 1e6;
    c.full_partial = 0.5;
    c.sliding_theta = 1e4;
    using LT = d1::LayerType;
    c.layer_types = {
        LT::Conv,    LT::Conv,    LT::Full,    LT::Conv,    LT::Sliding, LT::Conv,
        LT::Full,    LT::Conv,    LT::Sliding, LT::Conv,    LT::Full,    LT::Conv,
        LT::Sliding, LT::Conv,    LT::Full,    LT::Conv,    LT::Sliding, LT::Conv,
        LT::Full,    LT::Conv,    LT::Sliding, LT::Conv,    LT::Full,    LT::Conv,
    };
    return c;
}

Tp3Status Tp3ShardPlan::create(const d1::Config &cfg, const Tp3Config &tp_cfg, Tp3ShardPlan &out,
                               std::string &err) {
    out = Tp3ShardPlan{};
    if (tp_cfg.world_size != kWorldSize) {
        err = "only 3-way TP3 (world_size == 3) is supported";
        return Tp3Status::InvalidArgument;
    }
    if (tp_cfg.rank >= kWorldSize) {
        err = "rank must be in 0..2";
        return Tp3Status::InvalidArgument;
    }
    if (tp_cfg.transport_kind == Tp3TransportKind::TcpForbidden) {
        err = "TCP fallback is forbidden; RoCE v2 RDMA or local CPU test fabric required";
        return Tp3Status::ForbiddenTcpFallback;
    }
    if (tp_cfg.exactness != Tp3ExactnessContract::StrictBaselineZeroUlp ||
        (tp_cfg.transport_kind != Tp3TransportKind::RoceRdma &&
         tp_cfg.transport_kind != Tp3TransportKind::LocalCpuFabric) ||
        tp_cfg.max_tokens < 4 || tp_cfg.max_tokens > 8192 || tp_cfg.threads == 0 ||
        tp_cfg.threads > pool::BoundedSpinBarrier::kMaxParticipants) {
        err = "unsupported TP3 contract or resource limits";
        return Tp3Status::InvalidArgument;
    }
    if (tp_cfg.output_wire_dtype != Tp3WireDtype::Fp32) {
        err = "lossy BF16 wire truncation rejected under StrictBaselineZeroUlp contract";
        return Tp3Status::LossyWireRejected;
    }
    if (tp_cfg.exec_mode != Tp3ExecutionMode::FullKColumnShardAllGather) {
        err = "only FullKColumnShardAllGather execution mode is supported for 0-ULP TP3";
        return Tp3Status::ImpossibleSplitKZeroUlp;
    }
    if (!valid_geometry(cfg)) {
        err = "invalid model geometry for TP3 sharding";
        return Tp3Status::InvalidGeometry;
    }

    if (tp_cfg.prefix_rows &&
        (tp_cfg.prefix_rows + uint64_t(12) >= tp_cfg.max_tokens || cfg.layers < 2 ||
         cfg.layer_types[0] != d1::LayerType::Conv || cfg.layer_types[1] != d1::LayerType::Conv)) {
        err = "prefix cache requires two initial convolutions and room for live rows";
        return Tp3Status::InvalidArgument;
    }

    // Derive or validate Conv channel shards (704/672/672 for H=2048).
    if (all_zero3(tp_cfg.conv_shards)) {
        balanced_split3(cfg.hidden, 32, out.conv_shards);
    } else {
        for (uint32_t r = 0; r < kWorldSize; ++r) out.conv_shards[r] = tp_cfg.conv_shards[r];
    }
    if (all_zero3(tp_cfg.out_shards)) {
        for (uint32_t r = 0; r < kWorldSize; ++r) out.out_shards[r] = out.conv_shards[r];
    } else {
        for (uint32_t r = 0; r < kWorldSize; ++r) out.out_shards[r] = tp_cfg.out_shards[r];
    }
    if (all_zero3(tp_cfg.ffn_shards)) {
        if ((cfg.intermediate % 3) != 0) {
            err = "intermediate size is not divisible by 3";
            return Tp3Status::InvalidGeometry;
        }
        for (uint32_t r = 0; r < kWorldSize; ++r) out.ffn_shards[r] = cfg.intermediate / 3;
    } else {
        for (uint32_t r = 0; r < kWorldSize; ++r) out.ffn_shards[r] = tp_cfg.ffn_shards[r];
    }
    if (all_zero3(tp_cfg.q_heads)) {
        balanced_split3(cfg.heads, 1, out.q_heads);
    } else {
        for (uint32_t r = 0; r < kWorldSize; ++r) out.q_heads[r] = tp_cfg.q_heads[r];
    }

    int conv_sum = 0, out_sum = 0, ffn_sum = 0, q_sum = 0;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (out.conv_shards[r] <= 0 || out.out_shards[r] <= 0 || out.ffn_shards[r] <= 0 ||
            out.q_heads[r] <= 0 || out.conv_shards[r] > cfg.hidden - conv_sum ||
            out.out_shards[r] > cfg.hidden - out_sum || out.ffn_shards[r] > cfg.intermediate - ffn_sum ||
            out.q_heads[r] > cfg.heads - q_sum) {
            err = "invalid TP3 per-rank shard dimension";
            return Tp3Status::InvalidGeometry;
        }
        out.conv_offsets[r] = conv_sum;
        out.out_offsets[r] = out_sum;
        out.ffn_offsets[r] = ffn_sum;
        out.q_head_offsets[r] = q_sum;
        conv_sum += out.conv_shards[r];
        out_sum += out.out_shards[r];
        ffn_sum += out.ffn_shards[r];
        q_sum += out.q_heads[r];
    }
    if (conv_sum != cfg.hidden || out_sum != cfg.hidden || ffn_sum != cfg.intermediate ||
        q_sum != cfg.heads) {
        err = "TP3 shard dimensions do not sum to full model dimensions";
        return Tp3Status::InvalidGeometry;
    }

    // Replicated boundary KV heads per rank covering all assigned Q heads.
    const int gqa = cfg.heads / cfg.kv_heads;
    std::vector<bool> kv_covered(size_t(cfg.kv_heads), false);
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const int q0 = out.q_head_offsets[r];
        const int q1 = q0 + out.q_heads[r] - 1;
        const int kv0 = q0 / gqa;
        const int kv1 = q1 / gqa;
        out.kv_head_start[r] = kv0;
        out.kv_head_count[r] = kv1 - kv0 + 1;
        if (kv0 < 0 || kv1 >= cfg.kv_heads || out.kv_head_count[r] <= 0) {
            err = "invalid KV head replication span";
            return Tp3Status::InvalidGeometry;
        }
        for (int kh = kv0; kh <= kv1; ++kh) kv_covered[size_t(kh)] = true;
    }
    for (int kh = 0; kh < cfg.kv_heads; ++kh) {
        if (!kv_covered[size_t(kh)]) {
            err = "KV head coverage incomplete";
            return Tp3Status::InvalidGeometry;
        }
    }

    out.total_stages = uint32_t(cfg.layers) * 2u;

    // Exact N32 packed linear weight byte accounting (full-K column-sharded projections).
    const int H = cfg.hidden;
    const int I = cfg.intermediate;
    const int KV = cfg.kv_heads * cfg.head_dim;
    const int NH = cfg.heads;
    const bool pruned = has_pruned_tail_cfg(cfg);
    auto n32b = [](int n, int k) -> size_t {
        return kernels::packed_bf16_elems(n, k) * sizeof(uint16_t);
    };
    for (int li = 0; li < cfg.layers; ++li) {
        const bool is_conv = (cfg.layer_types[size_t(li)] == d1::LayerType::Conv);
        out.full_n32_linear_bytes += n32b(I, H) + n32b(I, H) + n32b(H, I);
        if (is_conv) {
            out.full_n32_linear_bytes += n32b(3 * H, H) + n32b(H, H);
        } else if (pruned && li == cfg.layers - 2) {
            out.full_n32_linear_bytes += n32b(2 * KV, H) + n32b(H + NH, H) + n32b(H, H);
        } else {
            out.full_n32_linear_bytes += n32b(H + 2 * KV + NH, H) + n32b(H, H);
        }
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            const int cr = out.conv_shards[r];
            const int orr = out.out_shards[r];
            const int fr = out.ffn_shards[r];
            const int qh = out.q_heads[r];
            const int kvc = out.kv_head_count[r];
            out.packed_n32_linear_bytes[r] += n32b(fr, H) + n32b(fr, H) + n32b(orr, I);
            if (is_conv) {
                out.packed_n32_linear_bytes[r] += n32b(3 * cr, H) + n32b(orr, H);
            } else if (pruned && li == cfg.layers - 2) {
                out.packed_n32_linear_bytes[r] +=
                    n32b(2 * kvc * cfg.head_dim, H) + n32b(qh * cfg.head_dim + qh, H) +
                    n32b(orr, H);
            } else {
                const int qkvg_rows = qh * cfg.head_dim + 2 * kvc * cfg.head_dim + qh;
                out.packed_n32_linear_bytes[r] += n32b(qkvg_rows, H) + n32b(orr, H);
            }
        }
    }
    if (tp_cfg.shard_vocab) {
        // Give lighter projection ranks enough rows to offset their smaller linear banks.
        const auto &linear = out.packed_n32_linear_bytes;
        const size_t largest = *std::max_element(std::begin(linear), std::end(linear));
        size_t extra[kWorldSize], total = 0;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            extra[r] = (largest - linear[r]) / (size_t(H) * sizeof(uint16_t));
            total += extra[r];
        }
        const bool balance = total < size_t(cfg.vocab);
        balanced_split3(cfg.vocab - (balance ? int(total) : 0), 1, out.vocab_count);
        int next = 0;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            if (balance) out.vocab_count[r] += int(extra[r]);
            out.vocab_begin[r] = next;
            next += out.vocab_count[r];
        }
    } else {
        std::fill_n(out.vocab_count, kWorldSize, cfg.vocab);
    }
    return Tp3Status::Ok;
}

Tp3Status validate_tp3_contract(const d1::Config &cfg, const Tp3Config &tp_cfg,
                                Tp3ShardPlan &out_plan, std::string &err) {
    return Tp3ShardPlan::create(cfg, tp_cfg, out_plan, err);
}

// ---------------------------------------------------------------------------
// SingleNodeReferenceModel (ground-truth 0-ULP unsharded 12x32 oracle)
// ---------------------------------------------------------------------------
Tp3Status SingleNodeReferenceModel::load_from_memory(const d1::Config &cfg,
                                                     const RawModelWeights &raw, int max_tokens,
                                                     std::string &err) {
    if (!valid_geometry(cfg) || max_tokens < 4 || max_tokens > 8192) {
        err = "invalid SingleNodeReferenceModel config";
        return Tp3Status::InvalidArgument;
    }
    const int H = cfg.hidden;
    const int I = cfg.intermediate;
    const int KV = cfg.kv_heads * cfg.head_dim;
    const int NH = cfg.heads;
    const int L = cfg.conv_l_cache;
    if ((!raw.layer_bank.empty() && raw.layer_bank.size() != size_t(cfg.layers)) ||
        raw.embed.size() != size_t(cfg.vocab) * size_t(H) || raw.embed_norm.size() != size_t(H)) {
        err = "invalid raw embed/embed_norm size";
        return Tp3Status::InvalidGeometry;
    }

    cfg_ = cfg;
    max_tokens_ = max_tokens;
    embed_ = raw.embed;
    embed_norm_ = raw.embed_norm;
    layers_.clear();
    layers_.resize(size_t(cfg.layers));
    const bool pruned = has_pruned_tail_cfg(cfg);

    struct Job {
        kernels::WeightSlice slices[4];
        size_t n_slices = 0;
        size_t dst_off = 0;
        int k = 0;
    };
    std::vector<Job> jobs;
    size_t total_packed = 0;
    auto add_one = [&](Linear &dst, const std::vector<uint16_t> &w, int n, int k) -> bool {
        if (w.size() != size_t(n) * size_t(k)) return false;
        dst = {n, k, total_packed};
        Job j{};
        j.slices[0] = {w.data(), n};
        j.n_slices = 1;
        j.dst_off = total_packed;
        j.k = k;
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(n, k);
        return true;
    };
    auto add_cat = [&](Linear &dst, std::initializer_list<std::pair<const uint16_t *, int>> srcs,
                       int k) {
        Job j{};
        int tn = 0;
        for (const auto &s : srcs) {
            j.slices[j.n_slices++] = {s.first, s.second};
            tn += s.second;
        }
        j.dst_off = total_packed;
        j.k = k;
        dst = {tn, k, total_packed};
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(tn, k);
    };

    for (int li = 0; li < cfg.layers; ++li) {
        const size_t bank_idx = raw.layer_bank.empty() ? size_t(li) : size_t(raw.layer_bank[li]);
        if (bank_idx >= raw.banks.size()) {
            err = "layer_bank index out of range";
            return Tp3Status::InvalidGeometry;
        }
        const RawLayerWeights &rw = raw.banks[bank_idx];
        Layer &l = layers_[size_t(li)];
        l.type = cfg.layer_types[size_t(li)];
        if (rw.type != l.type || !valid_norms(rw, cfg)) {
            err = "bank layer type or norm shape mismatch";
            return Tp3Status::InvalidGeometry;
        }
        l.op_norm = rw.op_norm;
        l.post_op_norm = rw.post_op_norm;
        l.ffn_norm = rw.ffn_norm;
        l.post_ffn_norm = rw.post_ffn_norm;
        if (!add_one(l.w1, rw.w1, I, H) || !add_one(l.w2, rw.w2, H, I) ||
            !add_one(l.w3, rw.w3, I, H)) {
            err = "FFN raw weight size mismatch";
            return Tp3Status::InvalidGeometry;
        }
        if (l.type == d1::LayerType::Conv) {
            if (!add_one(l.conv_in, rw.conv_in, 3 * H, H) ||
                !add_one(l.conv_out, rw.conv_out, H, H) ||
                rw.conv_w.size() != size_t(H) * size_t(L)) {
                err = "Conv raw weight size mismatch";
                return Tp3Status::InvalidGeometry;
            }
            l.conv_w_f32.resize(size_t(L) * size_t(H));
            for (int j = 0; j < L; ++j)
                for (int ch = 0; ch < H; ++ch)
                    l.conv_w_f32[size_t(j) * size_t(H) + size_t(ch)] =
                        kernels::bf16_to_f32(rw.conv_w[size_t(ch) * size_t(L) + size_t(j)]);
        } else {
            if (rw.q_proj.size() != size_t(H) * size_t(H) ||
                rw.k_proj.size() != size_t(KV) * size_t(H) ||
                rw.v_proj.size() != size_t(KV) * size_t(H) ||
                rw.o_proj.size() != size_t(H) * size_t(H) ||
                rw.gate_proj.size() != size_t(NH) * size_t(H)) {
                err = "Attn raw weight size mismatch";
                return Tp3Status::InvalidGeometry;
            }
            l.q_norm = rw.q_norm;
            l.k_norm = rw.k_norm;
            if (pruned && li == cfg.layers - 2) {
                add_cat(l.kv, {{rw.k_proj.data(), KV}, {rw.v_proj.data(), KV}}, H);
                add_cat(l.qg, {{rw.q_proj.data(), H}, {rw.gate_proj.data(), NH}}, H);
            } else {
                add_cat(l.qkvg,
                        {{rw.q_proj.data(), H},
                         {rw.k_proj.data(), KV},
                         {rw.v_proj.data(), KV},
                         {rw.gate_proj.data(), NH}},
                        H);
            }
            if (!add_one(l.o_proj, rw.o_proj, H, H)) return Tp3Status::InvalidGeometry;
        }
    }

    packed_weights_.resize(total_packed);
    for (const auto &j : jobs) {
        kernels::pack_bf16_concat_n32k2(j.slices, j.n_slices, packed_weights_.data() + j.dst_off,
                                        j.k);
    }
    build_rope_tables(cfg_, max_tokens_, full_cos_, full_sin_, sliding_cos_, sliding_sin_);
    return Tp3Status::Ok;
}

void SingleNodeReferenceModel::rmsnorm(const float *x, const uint16_t *w, float *y, int dim) const {
    rmsnorm_exact(x, w, y, dim, cfg_.norm_eps);
}

void SingleNodeReferenceModel::rope(float *x, int pos, bool full) const {
    apply_rope_exact(x, pos, full, cfg_.head_dim, full_cos_, full_sin_, sliding_cos_, sliding_sin_);
}

Tp3Status SingleNodeReferenceModel::forward_logits(
    const std::vector<int> &ids, int state_len, const std::vector<int> &question,
    const std::vector<size_t> &answer_slots, const std::vector<int> &option_ids,
    std::vector<float> &out, std::string &err) const {
    const int T = int(ids.size());
    if (T <= 0 || T > max_tokens_ || state_len < 0 || state_len > T || int(question.size()) != T) {
        err = "invalid reference forward inputs";
        return Tp3Status::InvalidArgument;
    }
    for (int id : ids) if (id < 0 || id >= cfg_.vocab) return Tp3Status::InvalidArgument;
    for (int id : option_ids) if (id < 0 || id >= cfg_.vocab) return Tp3Status::InvalidArgument;
    for (size_t slot : answer_slots) if (slot >= ids.size()) return Tp3Status::InvalidArgument;
    if (answer_slots.empty() || option_ids.empty()) {
        out.clear();
        return Tp3Status::Ok;
    }
    const int H = cfg_.hidden, I = cfg_.intermediate;
    const int HD = cfg_.head_dim, NH = cfg_.heads, NKV = cfg_.kv_heads;
    const int KV = NKV * HD;
    const int gqa = NH / NKV;
    const int lag = cfg_.conv_l_cache;
    const int history = lag - 1;

    std::vector<float> h(size_t(T) * size_t(H));
    for (int t = 0; t < T; ++t) {
        const uint16_t *erow = embed_.data() + size_t(ids[size_t(t)]) * size_t(H);
        float *dst = h.data() + size_t(t) * size_t(H);
        for (int c = 0; c < H; ++c) dst[c] = kernels::bf16_to_f32(erow[c]);
    }

    std::vector<uint16_t> bf16_buf;
    std::vector<uint32_t> ap_h(kernels::packed_a_u32_elems(T, H));
    std::vector<uint32_t> ap_i(kernels::packed_a_u32_elems(T, I));
    std::vector<float> hn(size_t(T) * size_t(H));
    std::vector<float> p1(size_t(T) * size_t(3 * H));
    std::vector<float> p2(size_t(T) * size_t(H));
    std::vector<float> qkvg(size_t(T) * size_t(H + 2 * KV + NH));
    std::vector<float> kv_buf(size_t(T) * size_t(2 * KV));
    std::vector<float> qg_buf(size_t(T) * size_t(H + NH));
    std::vector<float> k_pack(size_t(NKV) * size_t(T) * size_t(HD));
    std::vector<float> v_pack(size_t(NKV) * size_t(T) * size_t(HD));
    std::vector<float> tmp(static_cast<size_t>(std::max(H, HD)));
    std::vector<int> attn_keys(static_cast<size_t>(T));
    std::vector<float> attn_sc(static_cast<size_t>(T));
    std::vector<float> attn_head_out(static_cast<size_t>(HD));
    std::vector<float> conv_row_f32(static_cast<size_t>(H));

    auto norm_pack_h = [&](const float *x, const uint16_t *w, int m) {
        bf16_buf.resize(size_t(m) * size_t(H));
        for (int t = 0; t < m; ++t) {
            rmsnorm(x + size_t(t) * size_t(H), w, tmp.data(), H);
            f32_to_bf16_row(tmp.data(), bf16_buf.data() + size_t(t) * size_t(H), H);
        }
        kernels::pack_a_m12k2_bf16(bf16_buf.data(), ap_h.data(), m, H, 1);
    };

    auto gemm = [&](const uint32_t *ap, const Linear &lin, float *c, int m) {
        kernels::matmul_bf16_packed_ap(ap, packed_weights_.data() + lin.packed_off, c, m, lin.n,
                                       lin.k, 1);
    };

    auto run_post_op_ffn = [&](const Layer &l, float *res_h, const float *op_out, int m) {
        for (int t = 0; t < m; ++t) {
            float *rh = res_h + size_t(t) * size_t(H);
            rmsnorm(op_out + size_t(t) * size_t(H), l.post_op_norm.data(), tmp.data(), H);
            add_f32_inplace(rh, tmp.data(), H);
        }
        norm_pack_h(res_h, l.ffn_norm.data(), m);
        kernels::ffn_swiglu_pack_a(ap_h.data(), packed_weights_.data() + l.w1.packed_off,
                                   packed_weights_.data() + l.w3.packed_off, ap_i.data(), m, I, H,
                                   1);
        gemm(ap_i.data(), l.w2, hn.data(), m);
        for (int t = 0; t < m; ++t) {
            float *rh = res_h + size_t(t) * size_t(H);
            rmsnorm(hn.data() + size_t(t) * size_t(H), l.post_ffn_norm.data(), tmp.data(), H);
            add_f32_inplace(rh, tmp.data(), H);
        }
    };

    auto run_attn_to_bf16 = [&](d1::LayerType ltype, int m_q, const int *pos_map,
                                const float *q_base, int q_stride, int g_off) -> bool {
        const float scale = 1.0f / std::sqrt(float(HD));
        const size_t kv_head_stride = size_t(T) * size_t(HD);
        bf16_buf.assign(size_t(m_q) * size_t(H), 0u);
        for (int i = 0; i < m_q; ++i) {
            const int t = pos_map ? pos_map[i] : i;
            int nk = 0;
            for (int kv = 0; kv < T; ++kv) {
                if (d1::attention_allows(ltype, size_t(t), size_t(kv), size_t(state_len),
                                         question.data(), cfg_.sliding_window))
                    attn_keys[size_t(nk++)] = kv;
            }
            if (nk == 0) return false;
            const float *base_i = q_base + size_t(i) * size_t(q_stride);
            const float *g_row = base_i + g_off;
            for (int qh = 0; qh < NH; ++qh) {
                const int kh = qh / gqa;
                const float *qvec = base_i + size_t(qh) * size_t(HD);
                const float *k_head = k_pack.data() + size_t(kh) * kv_head_stride;
                const float *v_head = v_pack.data() + size_t(kh) * kv_head_stride;
                for (int j = 0; j < nk; ++j) {
                    attn_sc[size_t(j)] =
                        dot_head_exact(qvec, k_head + size_t(attn_keys[size_t(j)]) * size_t(HD),
                                       HD) *
                        scale;
                }
                bool bad = false;
                softmax_gate_row(attn_sc.data(), nk, g_row[qh], bad);
                if (bad) return false;
                v_weighted_sum_exact(attn_sc.data(), attn_keys.data(), nk, v_head, HD,
                                     attn_head_out.data());
                f32_to_bf16_row(attn_head_out.data(),
                                bf16_buf.data() + size_t(i) * size_t(H) + size_t(qh) * size_t(HD),
                                HD);
            }
        }
        kernels::pack_a_m12k2_bf16(bf16_buf.data(), ap_h.data(), m_q, H, 1);
        return true;
    };

    const bool prune_tail = has_pruned_tail_cfg(cfg_);
    const int full_end = prune_tail ? (cfg_.layers - 2) : cfg_.layers;

    for (int li = 0; li < full_end; ++li) {
        const Layer &l = layers_[size_t(li)];
        norm_pack_h(h.data(), l.op_norm.data(), T);
        if (l.type == d1::LayerType::Conv) {
            gemm(ap_h.data(), l.conv_in, p1.data(), T);
            for (int t = 0; t < T; ++t) {
                const float *b = p1.data() + size_t(t) * size_t(3 * H);
                const float *x = b + 2 * H;
                float *hv = p2.data() + size_t(t) * size_t(H);
                for (int ch = 0; ch < H; ++ch) hv[ch] = b[ch] * x[ch];
            }
            bf16_buf.resize(size_t(T) * size_t(H));
            for (int t = 0; t < T; ++t) {
                const float *c_ptr = p1.data() + size_t(t) * size_t(3 * H) + H;
                for (int ch = 0; ch < H; ++ch) {
                    float acc = 0.0f;
                    for (int j = 0; j < lag; ++j) {
                        const int src = t - history + j;
                        if (src < 0) continue;
                        acc = std::fma(l.conv_w_f32[size_t(j) * size_t(H) + size_t(ch)],
                                       p2[size_t(src) * size_t(H) + size_t(ch)], acc);
                    }
                    conv_row_f32[size_t(ch)] = acc * c_ptr[ch];
                }
                f32_to_bf16_row(conv_row_f32.data(), bf16_buf.data() + size_t(t) * size_t(H), H);
            }
            kernels::pack_a_m12k2_bf16(bf16_buf.data(), ap_h.data(), T, H, 1);
            gemm(ap_h.data(), l.conv_out, hn.data(), T);
            run_post_op_ffn(l, h.data(), hn.data(), T);
        } else {
            const int qkvg_stride = H + 2 * KV + NH;
            const size_t kv_head_stride = size_t(T) * size_t(HD);
            gemm(ap_h.data(), l.qkvg, qkvg.data(), T);
            const bool full = (l.type == d1::LayerType::Full);
            for (int t = 0; t < T; ++t) {
                float *base = qkvg.data() + size_t(t) * size_t(qkvg_stride);
                float *q_row = base;
                float *k_row = base + H;
                const float *v_row = base + H + KV;
                float *g_row = base + H + 2 * KV;
                for (int qh = 0; qh < NH; ++qh) {
                    float *qh_p = q_row + size_t(qh) * size_t(HD);
                    rmsnorm(qh_p, l.q_norm.data(), tmp.data(), HD);
                    std::memcpy(qh_p, tmp.data(), size_t(HD) * sizeof(float));
                    rope(qh_p, t, full);
                }
                for (int kh = 0; kh < NKV; ++kh) {
                    float *kd = k_pack.data() + size_t(kh) * kv_head_stride + size_t(t) * size_t(HD);
                    rmsnorm(k_row + size_t(kh) * size_t(HD), l.k_norm.data(), kd, HD);
                    rope(kd, t, full);
                    std::memcpy(v_pack.data() + size_t(kh) * kv_head_stride + size_t(t) * size_t(HD),
                                v_row + size_t(kh) * size_t(HD), size_t(HD) * sizeof(float));
                }
                for (int qh = 0; qh < NH; ++qh) g_row[qh] = sigmoid_f32(g_row[qh]);
            }
            if (!run_attn_to_bf16(l.type, T, nullptr, qkvg.data(), qkvg_stride, H + 2 * KV)) {
                err = "reference attention numerical failure";
                return Tp3Status::NonFinite;
            }
            gemm(ap_h.data(), l.o_proj, hn.data(), T);
            run_post_op_ffn(l, h.data(), hn.data(), T);
        }
    }

    std::vector<float> h_out;
    std::vector<int> slot_to_out;
    if (prune_tail) {
        std::vector<int> s_out;
        for (size_t s : answer_slots) s_out.push_back(int(s));
        std::sort(s_out.begin(), s_out.end());
        s_out.erase(std::unique(s_out.begin(), s_out.end()), s_out.end());
        const int M_out = int(s_out.size());
        slot_to_out.resize(answer_slots.size());
        for (size_t i = 0; i < answer_slots.size(); ++i) {
            slot_to_out[i] =
                int(std::lower_bound(s_out.begin(), s_out.end(), int(answer_slots[i])) -
                    s_out.begin());
        }
        std::vector<int> pos_to_s22(size_t(T), -1), s_22;
        for (int s : s_out) {
            for (int p = std::max(0, s - history); p <= s; ++p) {
                if (pos_to_s22[size_t(p)] < 0) {
                    pos_to_s22[size_t(p)] = 0;
                    s_22.push_back(p);
                }
            }
        }
        std::sort(s_22.begin(), s_22.end());
        const int M_22 = int(s_22.size());
        for (int i = 0; i < M_22; ++i) pos_to_s22[size_t(s_22[size_t(i)])] = i;

        std::vector<float> h_sub(size_t(M_22) * size_t(H));
        // Layer 22 Full Attention
        {
            const Layer &l = layers_[size_t(cfg_.layers - 2)];
            const size_t kv_head_stride = size_t(T) * size_t(HD);
            norm_pack_h(h.data(), l.op_norm.data(), T);
            gemm(ap_h.data(), l.kv, kv_buf.data(), T);
            for (int t = 0; t < T; ++t) {
                const float *k_row = kv_buf.data() + size_t(t) * size_t(2 * KV);
                const float *v_row = k_row + KV;
                for (int kh = 0; kh < NKV; ++kh) {
                    float *kd = k_pack.data() + size_t(kh) * kv_head_stride + size_t(t) * size_t(HD);
                    rmsnorm(k_row + size_t(kh) * size_t(HD), l.k_norm.data(), kd, HD);
                    rope(kd, t, true);
                    std::memcpy(v_pack.data() + size_t(kh) * kv_head_stride + size_t(t) * size_t(HD),
                                v_row + size_t(kh) * size_t(HD), size_t(HD) * sizeof(float));
                }
            }
            for (int i = 0; i < M_22; ++i)
                std::memcpy(h_sub.data() + size_t(i) * size_t(H),
                            h.data() + size_t(s_22[size_t(i)]) * size_t(H),
                            size_t(H) * sizeof(float));
            norm_pack_h(h_sub.data(), l.op_norm.data(), M_22);
            gemm(ap_h.data(), l.qg, qg_buf.data(), M_22);
            const int qg_stride = H + NH;
            for (int i = 0; i < M_22; ++i) {
                const int pos = s_22[size_t(i)];
                float *q_row = qg_buf.data() + size_t(i) * size_t(qg_stride);
                float *g_row = q_row + H;
                for (int qh = 0; qh < NH; ++qh) {
                    float *qh_p = q_row + size_t(qh) * size_t(HD);
                    rmsnorm(qh_p, l.q_norm.data(), tmp.data(), HD);
                    std::memcpy(qh_p, tmp.data(), size_t(HD) * sizeof(float));
                    rope(qh_p, pos, true);
                }
                for (int qh = 0; qh < NH; ++qh) g_row[qh] = sigmoid_f32(g_row[qh]);
            }
            if (!run_attn_to_bf16(d1::LayerType::Full, M_22, s_22.data(), qg_buf.data(), qg_stride,
                                  H)) {
                err = "reference L22 attention failed";
                return Tp3Status::NonFinite;
            }
            gemm(ap_h.data(), l.o_proj, hn.data(), M_22);
            run_post_op_ffn(l, h_sub.data(), hn.data(), M_22);
        }
        // Layer 23 Conv
        {
            const Layer &l = layers_[size_t(cfg_.layers - 1)];
            norm_pack_h(h_sub.data(), l.op_norm.data(), M_22);
            gemm(ap_h.data(), l.conv_in, p1.data(), M_22);
            for (int i = 0; i < M_22; ++i) {
                const float *b = p1.data() + size_t(i) * size_t(3 * H);
                const float *x = b + 2 * H;
                float *hv = p2.data() + size_t(i) * size_t(H);
                for (int ch = 0; ch < H; ++ch) hv[ch] = b[ch] * x[ch];
            }
            h_out.resize(size_t(M_out) * size_t(H));
            bf16_buf.resize(size_t(M_out) * size_t(H));
            for (int si = 0; si < M_out; ++si) {
                const int pos = s_out[size_t(si)];
                const int self_idx = pos_to_s22[size_t(pos)];
                std::memcpy(h_out.data() + size_t(si) * size_t(H),
                            h_sub.data() + size_t(self_idx) * size_t(H), size_t(H) * sizeof(float));
                const float *c_ptr = p1.data() + size_t(self_idx) * size_t(3 * H) + H;
                for (int ch = 0; ch < H; ++ch) {
                    float acc = 0.0f;
                    for (int j = 0; j < lag; ++j) {
                        const int src = pos - history + j;
                        if (src < 0) continue;
                        const int idx = pos_to_s22[size_t(src)];
                        acc = std::fma(l.conv_w_f32[size_t(j) * size_t(H) + size_t(ch)],
                                       p2[size_t(idx) * size_t(H) + size_t(ch)], acc);
                    }
                    conv_row_f32[size_t(ch)] = acc * c_ptr[ch];
                }
                f32_to_bf16_row(conv_row_f32.data(), bf16_buf.data() + size_t(si) * size_t(H), H);
            }
            kernels::pack_a_m12k2_bf16(bf16_buf.data(), ap_h.data(), M_out, H, 1);
            gemm(ap_h.data(), l.conv_out, hn.data(), M_out);
            run_post_op_ffn(l, h_out.data(), hn.data(), M_out);
        }
    }

    std::vector<float> res(answer_slots.size() * option_ids.size(), 0.0f);
    for (size_t si = 0; si < answer_slots.size(); ++si) {
        const float *src_h =
            prune_tail ? (h_out.data() + size_t(slot_to_out[si]) * size_t(H))
                       : (h.data() + answer_slots[si] * size_t(H));
        rmsnorm(src_h, embed_norm_.data(), tmp.data(), H);
        for (size_t oi = 0; oi < option_ids.size(); ++oi) {
            const uint16_t *erow = embed_.data() + size_t(option_ids[oi]) * size_t(H);
            float dot = 0.0f;
            for (int i = 0; i < H; ++i) dot += tmp[size_t(i)] * kernels::bf16_to_f32(erow[i]);
            if (!std::isfinite(dot)) {
                err = "non-finite reference logit";
                return Tp3Status::NonFinite;
            }
            res[si * option_ids.size() + oi] = dot;
        }
    }
    out = std::move(res);
    return Tp3Status::Ok;
}

// ---------------------------------------------------------------------------
// Tp3Model (CPU-only 3-way Full-K Column-Shard + Lossless AllGather)
// ---------------------------------------------------------------------------
Tp3Model::~Tp3Model() { unload(); }

void Tp3Model::unload() {
    pool_.reset();
    if (locked_weights_ && packed_weights_.data()) {
        ::munlock(packed_weights_.data(), packed_weights_.count * sizeof(uint16_t));
        locked_weights_ = false;
    }
    packed_weights_.clear();
    layers_.clear();
    std::vector<int>().swap(prefix_ids_);
    std::vector<float>().swap(prefix_hidden_);
    for (auto &tail : conv_tail_) std::vector<float>().swap(tail);
    std::vector<uint16_t>().swap(embed_);
    embed_norm_.clear();
    full_cos_.clear();
    full_sin_.clear();
    sliding_cos_.clear();
    sliding_sin_.clear();
    loaded_ = false;
}

void Tp3Model::init_rope_tables() {
    build_rope_tables(cfg_, int(tp_cfg_.max_tokens), full_cos_, full_sin_, sliding_cos_,
                      sliding_sin_);
}

void Tp3Model::rmsnorm(const float *x, const uint16_t *w, float *y, int dim) const {
    rmsnorm_exact(x, w, y, dim, cfg_.norm_eps);
}

void Tp3Model::rope(float *x, int pos, bool full) const {
    apply_rope_exact(x, pos, full, cfg_.head_dim, full_cos_, full_sin_, sliding_cos_, sliding_sin_);
}

Tp3Status Tp3Model::check_deadline(std::chrono::steady_clock::time_point deadline,
                                   std::string &err) const {
    if (deadline != std::chrono::steady_clock::time_point::max() &&
        std::chrono::steady_clock::now() >= deadline) {
        err = "TP3 armor timeout budget exceeded";
        return Tp3Status::Timeout;
    }
    return Tp3Status::Ok;
}

Tp3Status Tp3Model::load_from_memory(const d1::Config &cfg, const RawModelWeights &raw,
                                     const Tp3Config &tp_cfg, std::string &err) try {
    unload();
    Tp3ShardPlan plan;
    Tp3Status vst = validate_tp3_contract(cfg, tp_cfg, plan, err);
    if (vst != Tp3Status::Ok) return vst;

    const uint32_t r = tp_cfg.rank;
    const int H = cfg.hidden, I = cfg.intermediate;
    const int HD = cfg.head_dim, NH = cfg.heads, NKV = cfg.kv_heads;
    const int KV = NKV * HD;
    const int L = cfg.conv_l_cache;
    if ((!raw.layer_bank.empty() && raw.layer_bank.size() != size_t(cfg.layers)) ||
        raw.embed.size() != size_t(cfg.vocab) * size_t(H) || raw.embed_norm.size() != size_t(H)) {
        err = "raw embed/embed_norm shape mismatch";
        return Tp3Status::InvalidGeometry;
    }

    const int conv_n = plan.conv_shards[r];
    const int conv_off = plan.conv_offsets[r];
    const int out_n = plan.out_shards[r];
    const int out_off = plan.out_offsets[r];
    const int ffn_n = plan.ffn_shards[r];
    const int ffn_off = plan.ffn_offsets[r];
    const int qh_n = plan.q_heads[r];
    const int qh_off = plan.q_head_offsets[r];
    const int kv_start = plan.kv_head_start[r];
    const int kv_cnt = plan.kv_head_count[r];
    const bool pruned = has_pruned_tail_cfg(cfg);

    cfg_ = cfg;
    tp_cfg_ = tp_cfg;
    plan_ = plan;
    const uint16_t *first_row = raw.embed.data() + size_t(plan.vocab_begin[r]) * H;
    embed_.assign(first_row, first_row + size_t(plan.vocab_count[r]) * H);
    embed_norm_ = raw.embed_norm;
    layers_.resize(size_t(cfg.layers));

    struct PackJob {
        kernels::WeightSlice slices[4];
        size_t n_slices = 0;
        size_t dst_off = 0;
        int k = 0;
    };
    std::vector<PackJob> jobs;
    size_t total_packed = 0;
    auto push_slice = [&](Linear &dst, const uint16_t *base, int row_off, int n, int k) {
        dst = {n, k, total_packed};
        PackJob j{};
        j.slices[0] = {base + size_t(row_off) * size_t(k), n};
        j.n_slices = 1;
        j.dst_off = total_packed;
        j.k = k;
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(n, k);
    };
    auto push_concat = [&](Linear &dst,
                           std::initializer_list<std::pair<const uint16_t *, int>> srcs, int k) {
        PackJob j{};
        int tn = 0;
        for (const auto &s : srcs) {
            j.slices[j.n_slices++] = {s.first, s.second};
            tn += s.second;
        }
        j.dst_off = total_packed;
        j.k = k;
        dst = {tn, k, total_packed};
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(tn, k);
    };

    for (int li = 0; li < cfg.layers; ++li) {
        const size_t bank_idx = raw.layer_bank.empty() ? size_t(li) : size_t(raw.layer_bank[li]);
        if (bank_idx >= raw.banks.size()) {
            err = "layer_bank index out of range";
            unload();
            return Tp3Status::InvalidGeometry;
        }
        const RawLayerWeights &rw = raw.banks[bank_idx];
        Layer &l = layers_[size_t(li)];
        l.type = cfg.layer_types[size_t(li)];
        if (rw.type != l.type || !valid_norms(rw, cfg)) {
            err = "layer type or norm shape mismatch in bank";
            unload();
            return Tp3Status::InvalidGeometry;
        }
        l.op_norm = rw.op_norm;
        l.post_op_norm = rw.post_op_norm;
        l.ffn_norm = rw.ffn_norm;
        l.post_ffn_norm = rw.post_ffn_norm;

        // FFN: w1/w3 N-sharded [ffn_n, H]; w2 output-column sharded [out_n, I] (FULL K = I!).
        if (rw.w1.size() != size_t(I) * size_t(H) || rw.w3.size() != size_t(I) * size_t(H) ||
            rw.w2.size() != size_t(H) * size_t(I)) {
            err = "FFN weight shape mismatch";
            unload();
            return Tp3Status::InvalidGeometry;
        }
        push_slice(l.w1, rw.w1.data(), ffn_off, ffn_n, H);
        push_slice(l.w3, rw.w3.data(), ffn_off, ffn_n, H);
        push_slice(l.w2, rw.w2.data(), out_off, out_n, I);

        if (l.type == d1::LayerType::Conv) {
            if (rw.conv_in.size() != size_t(3 * H) * size_t(H) ||
                rw.conv_out.size() != size_t(H) * size_t(H) ||
                rw.conv_w.size() != size_t(H) * size_t(L)) {
                err = "Conv weight shape mismatch";
                unload();
                return Tp3Status::InvalidGeometry;
            }
            // conv_in: [b_r, c_r, x_r] channel shard [3*conv_n, H] (FULL K = H).
            push_concat(l.conv_in,
                        {{rw.conv_in.data() + size_t(conv_off) * size_t(H), conv_n},
                         {rw.conv_in.data() + size_t(H + conv_off) * size_t(H), conv_n},
                         {rw.conv_in.data() + size_t(2 * H + conv_off) * size_t(H), conv_n}},
                        H);
            // conv_out: output-column sharded [out_n, H] (FULL K = H!).
            push_slice(l.conv_out, rw.conv_out.data(), out_off, out_n, H);
            l.conv_w_f32.resize(size_t(L) * size_t(conv_n));
            for (int j = 0; j < L; ++j)
                for (int ch = 0; ch < conv_n; ++ch)
                    l.conv_w_f32[size_t(j) * size_t(conv_n) + size_t(ch)] = kernels::bf16_to_f32(
                        rw.conv_w[size_t(conv_off + ch) * size_t(L) + size_t(j)]);
        } else {
            if (rw.q_proj.size() != size_t(H) * size_t(H) ||
                rw.k_proj.size() != size_t(KV) * size_t(H) ||
                rw.v_proj.size() != size_t(KV) * size_t(H) ||
                rw.o_proj.size() != size_t(H) * size_t(H) ||
                rw.gate_proj.size() != size_t(NH) * size_t(H)) {
                err = "Attn weight shape mismatch";
                unload();
                return Tp3Status::InvalidGeometry;
            }
            l.q_norm = rw.q_norm;
            l.k_norm = rw.k_norm;
            const uint16_t *q_ptr = rw.q_proj.data() + size_t(qh_off * HD) * size_t(H);
            const uint16_t *k_ptr = rw.k_proj.data() + size_t(kv_start * HD) * size_t(H);
            const uint16_t *v_ptr = rw.v_proj.data() + size_t(kv_start * HD) * size_t(H);
            const uint16_t *g_ptr = rw.gate_proj.data() + size_t(qh_off) * size_t(H);
            if (pruned && li == cfg.layers - 2) {
                push_concat(l.kv, {{k_ptr, kv_cnt * HD}, {v_ptr, kv_cnt * HD}}, H);
                push_concat(l.qg, {{q_ptr, qh_n * HD}, {g_ptr, qh_n}}, H);
            } else {
                push_concat(l.qkvg,
                            {{q_ptr, qh_n * HD},
                             {k_ptr, kv_cnt * HD},
                             {v_ptr, kv_cnt * HD},
                             {g_ptr, qh_n}},
                            H);
            }
            // o_proj: output-column sharded [out_n, H] (FULL K = H!).
            push_slice(l.o_proj, rw.o_proj.data(), out_off, out_n, H);
        }
    }

    if (total_packed * sizeof(uint16_t) != plan_.packed_n32_linear_bytes[r]) {
        err = "internal packed N32 byte accounting mismatch";
        unload();
        return Tp3Status::InvalidGeometry;
    }
    if (!packed_weights_.resize(total_packed)) {
        err = "out of memory allocating rank N32 packed weights";
        unload();
        return Tp3Status::IoError;
    }

    pool::PoolConfig pcfg;
    pcfg.num_threads = tp_cfg.threads;
    pcfg.pin_threads = tp_cfg.pin_threads;
    if (pool::PersistentThreadPool::create(pcfg, pool_, err) != pool::PoolStatus::Ok) {
        unload();
        return Tp3Status::IoError;
    }

    pool_->parallel_for_checked(int(jobs.size()), [&](int /*tid*/, int begin, int end) {
        for (int idx = begin; idx < end; ++idx) {
            const PackJob &j = jobs[size_t(idx)];
            kernels::pack_bf16_concat_n32k2(j.slices, j.n_slices,
                                            packed_weights_.data() + j.dst_off, j.k);
        }
    });

    if (tp_cfg.mlock_weights) {
        if (::mlock(packed_weights_.data(), packed_weights_.count * sizeof(uint16_t)) != 0) {
            err = "mlock failed on rank packed weights";
            unload();
            return Tp3Status::IoError;
        }
        locked_weights_ = true;
    }

    init_rope_tables();
    loaded_ = true;
    return Tp3Status::Ok;
} catch (const pool::DispatchError &e) {
    err = e.what();
    unload();
    return Tp3Status::IoError;
}

Tp3Status Tp3Model::load_from_safetensors(const std::string &model_dir, const Tp3Config &tp_cfg,
                                          std::string &err) try {
    unload();
    d1::Config cfg;
    if (!d1::load_config(model_dir, cfg, err)) return Tp3Status::IoError;
    Tp3ShardPlan plan;
    Tp3Status vst = validate_tp3_contract(cfg, tp_cfg, plan, err);
    if (vst != Tp3Status::Ok) return vst;

    const std::string st_path = model_dir + "/model.safetensors";
    st::Header header;
    if (!st::read_header(st_path, header, err)) return Tp3Status::IoError;

    int fd = ::open(st_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + st_path;
        return Tp3Status::IoError;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        err = "fstat failed on " + st_path;
        return Tp3Status::IoError;
    }
    const size_t map_size = size_t(st.st_size);
    if (header.file_size != map_size) {
        ::close(fd);
        err = "safetensors size changed during load";
        return Tp3Status::IoError;
    }
    void *mapped = ::mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        err = "mmap failed on " + st_path;
        return Tp3Status::IoError;
    }
    struct MunmapGuard {
        void *p;
        size_t sz;
        ~MunmapGuard() {
            if (p) ::munmap(p, sz);
        }
    } unmap_guard{mapped, map_size};

    std::set<std::string> seen;
    auto find_bf16 = [&](const std::string &name,
                         std::initializer_list<int> shape) -> const uint16_t * {
        auto it = header.tensors.find(name);
        if (it == header.tensors.end()) {
            err = "missing tensor " + name;
            return nullptr;
        }
        const st::Tensor &t = it->second;
        if (t.dtype != "BF16" || t.shape.size() != shape.size()) {
            err = "tensor dtype/rank mismatch: " + name;
            return nullptr;
        }
        size_t idx = 0;
        for (int want : shape) {
            if (t.shape[idx++] != uint64_t(want)) {
                err = "tensor shape mismatch: " + name;
                return nullptr;
            }
        }
        seen.insert(name);
        return reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(mapped) +
                                                  header.data_base + t.begin);
    };

    const uint32_t r = tp_cfg.rank;
    const int H = cfg.hidden, I = cfg.intermediate;
    const int HD = cfg.head_dim, NH = cfg.heads, NKV = cfg.kv_heads;
    const int KV = NKV * HD;
    const int L = cfg.conv_l_cache;
    const int conv_n = plan.conv_shards[r], conv_off = plan.conv_offsets[r];
    const int out_n = plan.out_shards[r], out_off = plan.out_offsets[r];
    const int ffn_n = plan.ffn_shards[r], ffn_off = plan.ffn_offsets[r];
    const int qh_n = plan.q_heads[r], qh_off = plan.q_head_offsets[r];
    const int kv_start = plan.kv_head_start[r], kv_cnt = plan.kv_head_count[r];
    const bool pruned = has_pruned_tail_cfg(cfg);
    const std::string prefix = "model.language_model.";

    const uint16_t *emb = find_bf16(prefix + "embed_tokens.weight", {cfg.vocab, H});
    const uint16_t *emb_n = find_bf16(prefix + "embedding_norm.weight", {H});
    if (!emb || !emb_n) return Tp3Status::IoError;

    cfg_ = cfg;
    tp_cfg_ = tp_cfg;
    plan_ = plan;
    const uint16_t *first_row = emb + size_t(plan.vocab_begin[r]) * H;
    embed_.assign(first_row, first_row + size_t(plan.vocab_count[r]) * H);
    embed_norm_.assign(emb_n, emb_n + size_t(H));
    layers_.resize(size_t(cfg.layers));

    struct PackJob {
        kernels::WeightSlice slices[4];
        size_t n_slices = 0;
        size_t dst_off = 0;
        int k = 0;
    };
    std::vector<PackJob> jobs;
    size_t total_packed = 0;
    auto push_slice = [&](Linear &dst, const uint16_t *base, int row_off, int n, int k) {
        dst = {n, k, total_packed};
        PackJob j{};
        j.slices[0] = {base + size_t(row_off) * size_t(k), n};
        j.n_slices = 1;
        j.dst_off = total_packed;
        j.k = k;
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(n, k);
    };
    auto push_concat = [&](Linear &dst,
                           std::initializer_list<std::pair<const uint16_t *, int>> srcs, int k) {
        PackJob j{};
        int tn = 0;
        for (const auto &s : srcs) {
            j.slices[j.n_slices++] = {s.first, s.second};
            tn += s.second;
        }
        j.dst_off = total_packed;
        j.k = k;
        dst = {tn, k, total_packed};
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(tn, k);
    };

    for (int li = 0; li < cfg.layers; ++li) {
        const std::string lp = prefix + "layers." + std::to_string(li) + ".";
        Layer &l = layers_[size_t(li)];
        l.type = cfg.layer_types[size_t(li)];
        const uint16_t *on = find_bf16(lp + "operator_norm.weight", {H});
        const uint16_t *pon = find_bf16(lp + "post_operator_norm.weight", {H});
        const uint16_t *fn = find_bf16(lp + "ffn_norm.weight", {H});
        const uint16_t *pfn = find_bf16(lp + "post_ffn_norm.weight", {H});
        const uint16_t *w1 = find_bf16(lp + "feed_forward.w1.weight", {I, H});
        const uint16_t *w2 = find_bf16(lp + "feed_forward.w2.weight", {H, I});
        const uint16_t *w3 = find_bf16(lp + "feed_forward.w3.weight", {I, H});
        if (!on || !pon || !fn || !pfn || !w1 || !w2 || !w3) {
            unload();
            return Tp3Status::IoError;
        }
        l.op_norm.assign(on, on + H);
        l.post_op_norm.assign(pon, pon + H);
        l.ffn_norm.assign(fn, fn + H);
        l.post_ffn_norm.assign(pfn, pfn + H);
        push_slice(l.w1, w1, ffn_off, ffn_n, H);
        push_slice(l.w3, w3, ffn_off, ffn_n, H);
        push_slice(l.w2, w2, out_off, out_n, I);

        if (l.type == d1::LayerType::Conv) {
            const uint16_t *cin = find_bf16(lp + "conv.in_proj.weight", {3 * H, H});
            const uint16_t *cout = find_bf16(lp + "conv.out_proj.weight", {H, H});
            const uint16_t *cw = find_bf16(lp + "conv.conv.weight", {H, 1, L});
            if (!cin || !cout || !cw) {
                unload();
                return Tp3Status::IoError;
            }
            push_concat(l.conv_in,
                        {{cin + size_t(conv_off) * size_t(H), conv_n},
                         {cin + size_t(H + conv_off) * size_t(H), conv_n},
                         {cin + size_t(2 * H + conv_off) * size_t(H), conv_n}},
                        H);
            push_slice(l.conv_out, cout, out_off, out_n, H);
            l.conv_w_f32.resize(size_t(L) * size_t(conv_n));
            for (int j = 0; j < L; ++j)
                for (int ch = 0; ch < conv_n; ++ch)
                    l.conv_w_f32[size_t(j) * size_t(conv_n) + size_t(ch)] =
                        kernels::bf16_to_f32(cw[size_t(conv_off + ch) * size_t(L) + size_t(j)]);
        } else {
            const uint16_t *qp = find_bf16(lp + "self_attn.q_proj.weight", {H, H});
            const uint16_t *kp = find_bf16(lp + "self_attn.k_proj.weight", {KV, H});
            const uint16_t *vp = find_bf16(lp + "self_attn.v_proj.weight", {KV, H});
            const uint16_t *op = find_bf16(lp + "self_attn.o_proj.weight", {H, H});
            const uint16_t *gp = find_bf16(lp + "self_attn.gate_proj.weight", {NH, H});
            const uint16_t *qn = find_bf16(lp + "self_attn.q_norm.weight", {HD});
            const uint16_t *kn = find_bf16(lp + "self_attn.k_norm.weight", {HD});
            if (!qp || !kp || !vp || !op || !gp || !qn || !kn) {
                unload();
                return Tp3Status::IoError;
            }
            l.q_norm.assign(qn, qn + HD);
            l.k_norm.assign(kn, kn + HD);
            const uint16_t *q_ptr = qp + size_t(qh_off * HD) * size_t(H);
            const uint16_t *k_ptr = kp + size_t(kv_start * HD) * size_t(H);
            const uint16_t *v_ptr = vp + size_t(kv_start * HD) * size_t(H);
            const uint16_t *g_ptr = gp + size_t(qh_off) * size_t(H);
            if (pruned && li == cfg.layers - 2) {
                push_concat(l.kv, {{k_ptr, kv_cnt * HD}, {v_ptr, kv_cnt * HD}}, H);
                push_concat(l.qg, {{q_ptr, qh_n * HD}, {g_ptr, qh_n}}, H);
            } else {
                push_concat(l.qkvg,
                            {{q_ptr, qh_n * HD},
                             {k_ptr, kv_cnt * HD},
                             {v_ptr, kv_cnt * HD},
                             {g_ptr, qh_n}},
                            H);
            }
            push_slice(l.o_proj, op, out_off, out_n, H);
        }
    }
    for (const auto &kv : header.tensors) {
        if (kv.first.rfind(prefix, 0) == 0 && seen.find(kv.first) == seen.end()) {
            err = "unexpected text tensor " + kv.first;
            unload();
            return Tp3Status::IoError;
        }
    }

    if (!packed_weights_.resize(total_packed)) {
        err = "out of memory allocating rank N32 weights";
        unload();
        return Tp3Status::IoError;
    }
    pool::PoolConfig pcfg;
    pcfg.num_threads = tp_cfg.threads;
    pcfg.pin_threads = tp_cfg.pin_threads;
    if (pool::PersistentThreadPool::create(pcfg, pool_, err) != pool::PoolStatus::Ok) {
        unload();
        return Tp3Status::IoError;
    }
    pool_->parallel_for_checked(int(jobs.size()), [&](int /*tid*/, int begin, int end) {
        for (int idx = begin; idx < end; ++idx) {
            const PackJob &j = jobs[size_t(idx)];
            kernels::pack_bf16_concat_n32k2(j.slices, j.n_slices,
                                            packed_weights_.data() + j.dst_off, j.k);
        }
    });
    if (tp_cfg.mlock_weights) {
        if (::mlock(packed_weights_.data(), packed_weights_.count * sizeof(uint16_t)) != 0) {
            err = "mlock failed on rank packed weights";
            unload();
            return Tp3Status::IoError;
        }
        locked_weights_ = true;
    }
    // MunmapGuard automatically unmaps the full safetensors file here, releasing vision pages.
    init_rope_tables();
    loaded_ = true;
    return Tp3Status::Ok;
} catch (const pool::DispatchError &e) {
    err = e.what();
    unload();
    return Tp3Status::IoError;
}

Tp3Status Tp3Model::begin_forward(Tp3Transport &transport, std::string &err) {
    if (epoch_ == UINT64_MAX) {
        err = "TP3 epoch exhausted";
        return Tp3Status::SequenceMismatch;
    }
    return transport.begin_epoch(++epoch_, err);
}

Tp3Status Tp3Model::forward_logits(const std::vector<int> &ids, int state_len,
                                   const std::vector<int> &question,
                                   const std::vector<size_t> &answer_slots,
                                   const std::vector<int> &option_ids,
                                   std::chrono::steady_clock::time_point deadline,
                                   Tp3Transport *transport, std::vector<float> &out,
                                   std::string &err, int warm_cached_rows) try {
    if (!loaded_) {
        err = "Tp3Model not loaded";
        return Tp3Status::InvalidArgument;
    }
    if (!transport) {
        err = "TP3 transport is null (no silent fallback to single-node execution)";
        return Tp3Status::MissingTransport;
    }
    if (transport->kind() == Tp3TransportKind::TcpForbidden) {
        err = "TCP transport fallback is forbidden";
        return Tp3Status::ForbiddenTcpFallback;
    }
    const int T = int(ids.size());
    if (T <= 0 || T > int(tp_cfg_.max_tokens) || state_len < 0 || state_len > T ||
        int(question.size()) != T) {
        err = "invalid TP3 forward inputs";
        return Tp3Status::InvalidArgument;
    }
    for (int id : ids)
        if (id < 0 || id >= cfg_.vocab) {
            err = "token id out of range";
            return Tp3Status::InvalidArgument;
        }
    for (size_t s : answer_slots)
        if (s >= size_t(T)) {
            err = "answer slot out of range";
            return Tp3Status::InvalidArgument;
        }
    for (int id : option_ids)
        if (id < 0 || id >= cfg_.vocab) {
            err = "option token id out of range";
            return Tp3Status::InvalidArgument;
        }
    const int prefix = int(tp_cfg_.prefix_rows);
    if (warm_cached_rows != 0 &&
        (warm_cached_rows != prefix || prefix >= T - 12 || prefix_ids_.size() != size_t(prefix) ||
         !std::equal(prefix_ids_.begin(), prefix_ids_.end(), ids.begin()))) {
        err = "missing, stale or invalid warm prefix";
        return Tp3Status::InvalidArgument;
    }

    if (transport->kind() != tp_cfg_.transport_kind) {
        err = "TP3 transport kind differs from configured transport";
        return Tp3Status::InvalidArgument;
    }
    Tp3Status hst = transport->check_health(tp_cfg_.rank, err);
    if (hst != Tp3Status::Ok) return hst;
    hst = check_deadline(deadline, err);
    if (hst != Tp3Status::Ok) return hst;

    if (answer_slots.empty() || option_ids.empty()) {
        out.clear();
        return Tp3Status::Ok;
    }
    const uint32_t r = tp_cfg_.rank;
    const int H = cfg_.hidden, I = cfg_.intermediate;
    const int HD = cfg_.head_dim, NH = cfg_.heads, NKV = cfg_.kv_heads;
    const int gqa = NH / NKV;
    const int lag = cfg_.conv_l_cache;
    const int history = lag - 1;
    const int conv_n = plan_.conv_shards[r];
    const int out_n = plan_.out_shards[r];
    const int ffn_n = plan_.ffn_shards[r];
    const int qh_n = plan_.q_heads[r];
    const int qh_off = plan_.q_head_offsets[r];
    const int kv_start = plan_.kv_head_start[r];
    const int kv_cnt = plan_.kv_head_count[r];

    hst = begin_forward(*transport, err);
    if (hst != Tp3Status::Ok) return hst;
    uint32_t seq_counter = 0u;
    EmbeddingBatch embed;
    if (tp_cfg_.shard_vocab) {
        embed.add(ids, option_ids);
        hst = embed.gather(plan_, r, H, embed_, epoch_, seq_counter, *transport, deadline, err);
        if (hst != Tp3Status::Ok) return hst;
    }
    std::vector<float> h(size_t(T) * size_t(H));
    for (int t = 0; t < T; ++t) {
        const uint16_t *erow = embed.lookup(ids[size_t(t)], H, embed_);
        float *dst = h.data() + size_t(t) * size_t(H);
        for (int c = 0; c < H; ++c) dst[c] = kernels::bf16_to_f32(erow[c]);
    }

    std::vector<uint16_t> local_bf16, full_bf16;
    std::vector<uint32_t> ap_h(kernels::packed_a_u32_elems(T, H));
    std::vector<uint32_t> ap_local(kernels::packed_a_u32_elems(T, ffn_n));
    std::vector<uint32_t> ap_i(kernels::packed_a_u32_elems(T, I));
    std::vector<float> local_out(size_t(T) * size_t(out_n));
    std::vector<float> full_out(size_t(T) * size_t(H));
    std::vector<float> p1(size_t(T) * size_t(3 * conv_n));
    std::vector<float> p2(size_t(T) * size_t(conv_n));
    const int qkvg_stride = qh_n * HD + 2 * kv_cnt * HD + qh_n;
    std::vector<float> qkvg(size_t(T) * size_t(qkvg_stride));
    std::vector<float> kv_buf(size_t(T) * size_t(2 * kv_cnt * HD));
    std::vector<float> qg_buf(size_t(T) * size_t(qh_n * HD + qh_n));
    std::vector<float> k_pack(size_t(kv_cnt) * size_t(T) * size_t(HD));
    std::vector<float> v_pack(size_t(kv_cnt) * size_t(T) * size_t(HD));
    std::vector<uint8_t> wire_scratch;
    std::vector<float> tmp_row(static_cast<size_t>(std::max(H, HD)));
    const size_t nthr = std::max<size_t>(1u, size_t(pool_->num_threads()));
    const size_t thr_f32_stride =
        ((static_cast<size_t>(std::max({H, conv_n, HD})) + 15u) / 16u) * 16u;
    const size_t thr_tok_stride = ((static_cast<size_t>(T) + 15u) / 16u) * 16u;
    const size_t thr_hd_stride = ((static_cast<size_t>(HD) + 15u) / 16u) * 16u;
    std::vector<float> thr_f32(nthr * thr_f32_stride);
    std::vector<int> thr_keys(nthr * thr_tok_stride);
    std::vector<float> thr_sc(nthr * thr_tok_stride);
    std::vector<float> thr_head_out(nthr * thr_hd_stride);

    uint32_t stage_counter = 0u;

    auto norm_pack_h = [&](const float *x, const uint16_t *w, int m) {
        full_bf16.resize(size_t(m) * size_t(H));
        pool_->parallel_for_checked(m, [&](int tid, int begin, int end) {
            float *ltmp = thr_f32.data() + size_t(tid) * thr_f32_stride;
            for (int t = begin; t < end; ++t) {
                rmsnorm(x + size_t(t) * size_t(H), w, ltmp, H);
                f32_to_bf16_row(ltmp, full_bf16.data() + size_t(t) * size_t(H), H);
            }
        });
        kernels::pack_a_m12k2_bf16(full_bf16.data(), ap_h.data(), m, H, pool_.get());
    };

    auto gemm = [&](const uint32_t *ap, const Linear &lin, float *c, int m) {
        kernels::matmul_bf16_packed_ap(ap, packed_weights_.data() + lin.packed_off, c, m, lin.n,
                                       lin.k, pool_.get());
    };

    auto sync_fullk_projection = [&](uint32_t layer_idx, Tp3StageOp op, int m,
                                     const uint16_t *local_k_bf16, const int k_cols[kWorldSize],
                                     int full_k, const Linear &proj_lin,
                                     std::vector<uint32_t> &ap_dst, float *out_f32) -> Tp3Status {
        const uint32_t my_stage = stage_counter++;
        // Phase 1: Lossless BF16 AllGather of K-input activations.
        Tp3CollectiveTag tag_in{};
        tag_in.epoch = epoch_;
        tag_in.seq = seq_counter++;
        tag_in.stage_idx = my_stage;
        tag_in.layer_idx = layer_idx;
        tag_in.op = op;
        tag_in.phase = Tp3ExchangePhase::InputKAllGatherBf16;
        tag_in.wire_dtype = Tp3WireDtype::Bf16;
        tag_in.rows = uint32_t(m);
        for (uint32_t k = 0; k < kWorldSize; ++k) tag_in.rank_cols[k] = uint32_t(k_cols[k]);

        full_bf16.resize(size_t(m) * size_t(full_k));
        Tp3Status st = transport->allgather_bf16_rows(r, tag_in, local_k_bf16, full_bf16.data(),
                                                      wire_scratch, deadline, err);
        if (st != Tp3Status::Ok) return st;

        // Pack full K into M12_K2 and compute rank's disjoint output columns [m, out_n] with
        // FULL K in exact ascending high-word-first VDPBF16PS order (0 ULP!).
        kernels::pack_a_m12k2_bf16(full_bf16.data(), ap_dst.data(), m, full_k, pool_.get());
        gemm(ap_dst.data(), proj_lin, local_out.data(), m);

        // Phase 2: Lossless FP32 AllGather of disjoint output columns [m, out_shards] -> [m, H].
        Tp3CollectiveTag tag_out{};
        tag_out.epoch = epoch_;
        tag_out.seq = seq_counter++;
        tag_out.stage_idx = my_stage;
        tag_out.layer_idx = layer_idx;
        tag_out.op = op;
        tag_out.phase = Tp3ExchangePhase::OutputColAllGatherFp32;
        tag_out.wire_dtype = tp_cfg_.output_wire_dtype;
        tag_out.rows = uint32_t(m);
        for (uint32_t k = 0; k < kWorldSize; ++k)
            tag_out.rank_cols[k] = uint32_t(plan_.out_shards[k]);

        return transport->allgather_fp32_rows(r, tag_out, local_out.data(), out_f32, wire_scratch,
                                              deadline, err);
    };

    auto run_post_op_and_ffn = [&](uint32_t li, const Layer &l, float *res_h, const float *op_out,
                                   int m) -> Tp3Status {
        pool_->parallel_for_checked(m, [&](int tid, int begin, int end) {
            float *ltmp = thr_f32.data() + size_t(tid) * thr_f32_stride;
            for (int t = begin; t < end; ++t) {
                float *rh = res_h + size_t(t) * size_t(H);
                rmsnorm(op_out + size_t(t) * size_t(H), l.post_op_norm.data(), ltmp, H);
                add_f32_inplace(rh, ltmp, H);
            }
        });
        norm_pack_h(res_h, l.ffn_norm.data(), m);
        kernels::ffn_swiglu_pack_a(ap_h.data(), packed_weights_.data() + l.w1.packed_off,
                                   packed_weights_.data() + l.w3.packed_off, ap_local.data(), m,
                                   ffn_n, H, pool_.get());
        local_bf16.resize(size_t(m) * size_t(ffn_n));
        unpack_ap_m12k2_to_bf16(ap_local.data(), local_bf16.data(), m, ffn_n);

        Tp3Status st = sync_fullk_projection(li, Tp3StageOp::FfnW2, m, local_bf16.data(),
                                             plan_.ffn_shards, I, l.w2, ap_i, full_out.data());
        if (st != Tp3Status::Ok) return st;

        pool_->parallel_for_checked(m, [&](int tid, int begin, int end) {
            float *ltmp = thr_f32.data() + size_t(tid) * thr_f32_stride;
            for (int t = begin; t < end; ++t) {
                float *rh = res_h + size_t(t) * size_t(H);
                rmsnorm(full_out.data() + size_t(t) * size_t(H), l.post_ffn_norm.data(), ltmp, H);
                add_f32_inplace(rh, ltmp, H);
            }
        });
        return Tp3Status::Ok;
    };

    auto run_local_attn_to_bf16 = [&](d1::LayerType ltype, int m_q, const int *pos_map,
                                      const float *q_base, int q_stride, int g_off) -> bool {
        const float scale = 1.0f / std::sqrt(float(HD));
        const size_t kv_head_stride = size_t(T) * size_t(HD);
        const int local_q_cols = qh_n * HD;
        local_bf16.assign(size_t(m_q) * size_t(local_q_cols), 0u);
        std::atomic<bool> failed{false};
        pool_->parallel_for_checked(m_q, [&](int tid, int begin, int end) {
            int *keys = thr_keys.data() + size_t(tid) * thr_tok_stride;
            float *sc = thr_sc.data() + size_t(tid) * thr_tok_stride;
            float *head_out = thr_head_out.data() + size_t(tid) * thr_hd_stride;
            for (int i = begin; i < end; ++i) {
                const int t = pos_map ? pos_map[i] : i;
                int nk = 0;
                for (int kv = 0; kv < T; ++kv) {
                    if (d1::attention_allows(ltype, size_t(t), size_t(kv), size_t(state_len),
                                             question.data(), cfg_.sliding_window))
                        keys[nk++] = kv;
                }
                if (nk == 0) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                const float *base_i = q_base + size_t(i) * size_t(q_stride);
                const float *g_row = base_i + g_off;
                for (int lh = 0; lh < qh_n; ++lh) {
                    const int abs_q = qh_off + lh;
                    const int local_kh = (abs_q / gqa) - kv_start;
                    const float *qvec = base_i + size_t(lh) * size_t(HD);
                    const float *k_head = k_pack.data() + size_t(local_kh) * kv_head_stride;
                    const float *v_head = v_pack.data() + size_t(local_kh) * kv_head_stride;
                    for (int j = 0; j < nk; ++j) {
                        sc[j] = dot_head_exact(qvec, k_head + size_t(keys[j]) * size_t(HD), HD) *
                                scale;
                    }
                    bool bad = false;
                    softmax_gate_row(sc, nk, g_row[lh], bad);
                    if (bad) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    v_weighted_sum_exact(sc, keys, nk, v_head, HD, head_out);
                    f32_to_bf16_row(head_out,
                                    local_bf16.data() + size_t(i) * size_t(local_q_cols) +
                                        size_t(lh) * size_t(HD),
                                    HD);
                }
            }
        });
        return !failed.load(std::memory_order_acquire);
    };

    const int attn_k_cols[kWorldSize] = {plan_.q_heads[0] * HD, plan_.q_heads[1] * HD,
                                         plan_.q_heads[2] * HD};
    const bool prune_tail = has_pruned_tail_cfg(cfg_);
    const int full_end = prune_tail ? (cfg_.layers - 2) : cfg_.layers;

    const bool prime = !warm_cached_rows && prefix > 0 && prefix < T - 12;
    if (!warm_cached_rows) prefix_ids_.clear();
    if (warm_cached_rows) std::copy(prefix_hidden_.begin(), prefix_hidden_.end(), h.begin());

    for (int li = 0; li < full_end; ++li) {
        Tp3Status dst = check_deadline(deadline, err);
        if (dst != Tp3Status::Ok) return dst;
        const Layer &l = layers_[size_t(li)];
        if (l.type == d1::LayerType::Conv) {
            const int row_off = (li < 2 && warm_cached_rows > 0) ? warm_cached_rows : 0;
            const int count = T - row_off;
            norm_pack_h(h.data() + size_t(row_off) * size_t(H), l.op_norm.data(), count);
            gemm(ap_h.data(), l.conv_in, p1.data(), count);
            if (row_off > 0) {
                const auto &tail = conv_tail_[li];
                std::copy(tail.begin(), tail.end(), p2.data() + size_t(prefix) * conv_n - tail.size());
            }
            pool_->parallel_for_checked(count, [&](int /*tid*/, int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    const float *b = p1.data() + size_t(t) * size_t(3 * conv_n);
                    const float *x = b + 2 * conv_n;
                    float *hv = p2.data() + size_t(row_off + t) * size_t(conv_n);
                    for (int ch = 0; ch < conv_n; ++ch) hv[ch] = b[ch] * x[ch];
                }
            });
            if (prime && li < 2) {
                conv_tail_[li].assign(p2.data() + size_t(std::max(0, prefix - history)) * conv_n,
                                      p2.data() + size_t(prefix) * conv_n);
            }
            local_bf16.resize(size_t(count) * size_t(conv_n));
            pool_->parallel_for_checked(count, [&](int tid, int begin, int end) {
                float *row_f32 = thr_f32.data() + size_t(tid) * thr_f32_stride;
                for (int t = begin; t < end; ++t) {
                    const float *c_ptr = p1.data() + size_t(t) * size_t(3 * conv_n) + conv_n;
                    for (int ch = 0; ch < conv_n; ++ch) {
                        float acc = 0.0f;
                        for (int j = 0; j < lag; ++j) {
                            const int src = row_off + t - history + j;
                            if (src < 0) continue;
                            acc = std::fma(l.conv_w_f32[size_t(j) * size_t(conv_n) + size_t(ch)],
                                           p2[size_t(src) * size_t(conv_n) + size_t(ch)], acc);
                        }
                        row_f32[ch] = acc * c_ptr[ch];
                    }
                    f32_to_bf16_row(row_f32, local_bf16.data() + size_t(t) * size_t(conv_n),
                                    conv_n);
                }
            });
            Tp3Status st = sync_fullk_projection(uint32_t(li), Tp3StageOp::ConvOut, count,
                                                 local_bf16.data(), plan_.conv_shards, H,
                                                 l.conv_out, ap_h, full_out.data());
            if (st != Tp3Status::Ok) return st;
            st = run_post_op_and_ffn(uint32_t(li), l, h.data() + size_t(row_off) * size_t(H),
                                     full_out.data(), count);
            if (st != Tp3Status::Ok) return st;
            if (prime && li == 1) prefix_hidden_.assign(h.data(), h.data() + size_t(prefix) * H);
        } else {
            norm_pack_h(h.data(), l.op_norm.data(), T);
            gemm(ap_h.data(), l.qkvg, qkvg.data(), T);
            const bool full = (l.type == d1::LayerType::Full);
            const size_t kv_head_stride = size_t(T) * size_t(HD);
            pool_->parallel_for_checked(T, [&](int tid, int begin, int end) {
                float *ltmp = thr_f32.data() + size_t(tid) * thr_f32_stride;
                for (int t = begin; t < end; ++t) {
                    float *base = qkvg.data() + size_t(t) * size_t(qkvg_stride);
                    float *q_row = base;
                    float *k_row = base + qh_n * HD;
                    const float *v_row = k_row + kv_cnt * HD;
                    float *g_row = base + qh_n * HD + 2 * kv_cnt * HD;
                    for (int lh = 0; lh < qh_n; ++lh) {
                        float *qh_p = q_row + size_t(lh) * size_t(HD);
                        rmsnorm(qh_p, l.q_norm.data(), ltmp, HD);
                        std::memcpy(qh_p, ltmp, size_t(HD) * sizeof(float));
                        rope(qh_p, t, full);
                    }
                    for (int lkh = 0; lkh < kv_cnt; ++lkh) {
                        float *kd =
                            k_pack.data() + size_t(lkh) * kv_head_stride + size_t(t) * size_t(HD);
                        rmsnorm(k_row + size_t(lkh) * size_t(HD), l.k_norm.data(), kd, HD);
                        rope(kd, t, full);
                        std::memcpy(v_pack.data() + size_t(lkh) * kv_head_stride +
                                        size_t(t) * size_t(HD),
                                    v_row + size_t(lkh) * size_t(HD), size_t(HD) * sizeof(float));
                    }
                    for (int lh = 0; lh < qh_n; ++lh) g_row[lh] = sigmoid_f32(g_row[lh]);
                }
            });
            if (!run_local_attn_to_bf16(l.type, T, nullptr, qkvg.data(), qkvg_stride,
                                        qh_n * HD + 2 * kv_cnt * HD)) {
                err = "TP3 attention numerical failure";
                return Tp3Status::NonFinite;
            }
            Tp3Status st = sync_fullk_projection(uint32_t(li), Tp3StageOp::AttnOProj, T,
                                                 local_bf16.data(), attn_k_cols, H, l.o_proj, ap_h,
                                                 full_out.data());
            if (st != Tp3Status::Ok) return st;
            st = run_post_op_and_ffn(uint32_t(li), l, h.data(), full_out.data(), T);
            if (st != Tp3Status::Ok) return st;
        }
    }

    std::vector<float> h_out;
    std::vector<int> slot_to_out;
    if (prune_tail) {
        std::vector<int> s_out;
        for (size_t s : answer_slots) s_out.push_back(int(s));
        std::sort(s_out.begin(), s_out.end());
        s_out.erase(std::unique(s_out.begin(), s_out.end()), s_out.end());
        const int M_out = int(s_out.size());
        slot_to_out.resize(answer_slots.size());
        for (size_t i = 0; i < answer_slots.size(); ++i) {
            slot_to_out[i] =
                int(std::lower_bound(s_out.begin(), s_out.end(), int(answer_slots[i])) -
                    s_out.begin());
        }
        std::vector<int> pos_to_s22(size_t(T), -1), s_22;
        for (int s : s_out) {
            for (int p = std::max(0, s - history); p <= s; ++p) {
                if (pos_to_s22[size_t(p)] < 0) {
                    pos_to_s22[size_t(p)] = 0;
                    s_22.push_back(p);
                }
            }
        }
        std::sort(s_22.begin(), s_22.end());
        const int M_22 = int(s_22.size());
        for (int i = 0; i < M_22; ++i) pos_to_s22[size_t(s_22[size_t(i)])] = i;

        std::vector<float> h_sub(size_t(M_22) * size_t(H));
        // Layer 22 Full Attention (pruned to S_22)
        {
            const uint32_t li = uint32_t(cfg_.layers - 2);
            Tp3Status dst = check_deadline(deadline, err);
            if (dst != Tp3Status::Ok) return dst;
            const Layer &l = layers_[li];
            const size_t kv_head_stride = size_t(T) * size_t(HD);
            norm_pack_h(h.data(), l.op_norm.data(), T);
            gemm(ap_h.data(), l.kv, kv_buf.data(), T);
            pool_->parallel_for_checked(T, [&](int /*tid*/, int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    const float *k_row = kv_buf.data() + size_t(t) * size_t(2 * kv_cnt * HD);
                    const float *v_row = k_row + kv_cnt * HD;
                    for (int lkh = 0; lkh < kv_cnt; ++lkh) {
                        float *kd =
                            k_pack.data() + size_t(lkh) * kv_head_stride + size_t(t) * size_t(HD);
                        rmsnorm(k_row + size_t(lkh) * size_t(HD), l.k_norm.data(), kd, HD);
                        rope(kd, t, true);
                        std::memcpy(v_pack.data() + size_t(lkh) * kv_head_stride +
                                        size_t(t) * size_t(HD),
                                    v_row + size_t(lkh) * size_t(HD), size_t(HD) * sizeof(float));
                    }
                }
            });
            for (int i = 0; i < M_22; ++i)
                std::memcpy(h_sub.data() + size_t(i) * size_t(H),
                            h.data() + size_t(s_22[size_t(i)]) * size_t(H),
                            size_t(H) * sizeof(float));
            norm_pack_h(h_sub.data(), l.op_norm.data(), M_22);
            gemm(ap_h.data(), l.qg, qg_buf.data(), M_22);
            const int qg_stride = qh_n * HD + qh_n;
            for (int i = 0; i < M_22; ++i) {
                const int pos = s_22[size_t(i)];
                float *q_row = qg_buf.data() + size_t(i) * size_t(qg_stride);
                float *g_row = q_row + qh_n * HD;
                for (int lh = 0; lh < qh_n; ++lh) {
                    float *qh_p = q_row + size_t(lh) * size_t(HD);
                    rmsnorm(qh_p, l.q_norm.data(), tmp_row.data(), HD);
                    std::memcpy(qh_p, tmp_row.data(), size_t(HD) * sizeof(float));
                    rope(qh_p, pos, true);
                }
                for (int lh = 0; lh < qh_n; ++lh) g_row[lh] = sigmoid_f32(g_row[lh]);
            }
            if (!run_local_attn_to_bf16(d1::LayerType::Full, M_22, s_22.data(), qg_buf.data(),
                                        qg_stride, qh_n * HD)) {
                err = "TP3 L22 attention failed";
                return Tp3Status::NonFinite;
            }
            Tp3Status st = sync_fullk_projection(li, Tp3StageOp::AttnOProj, M_22, local_bf16.data(),
                                                 attn_k_cols, H, l.o_proj, ap_h, full_out.data());
            if (st != Tp3Status::Ok) return st;
            st = run_post_op_and_ffn(li, l, h_sub.data(), full_out.data(), M_22);
            if (st != Tp3Status::Ok) return st;
        }
        // Layer 23 Conv (pruned to S_out)
        {
            const uint32_t li = uint32_t(cfg_.layers - 1);
            Tp3Status dst = check_deadline(deadline, err);
            if (dst != Tp3Status::Ok) return dst;
            const Layer &l = layers_[li];
            norm_pack_h(h_sub.data(), l.op_norm.data(), M_22);
            gemm(ap_h.data(), l.conv_in, p1.data(), M_22);
            for (int i = 0; i < M_22; ++i) {
                const float *b = p1.data() + size_t(i) * size_t(3 * conv_n);
                const float *x = b + 2 * conv_n;
                float *hv = p2.data() + size_t(i) * size_t(conv_n);
                for (int ch = 0; ch < conv_n; ++ch) hv[ch] = b[ch] * x[ch];
            }
            h_out.resize(size_t(M_out) * size_t(H));
            local_bf16.resize(size_t(M_out) * size_t(conv_n));
            float *row_f32 = thr_f32.data();
            for (int si = 0; si < M_out; ++si) {
                const int pos = s_out[size_t(si)];
                const int self_idx = pos_to_s22[size_t(pos)];
                std::memcpy(h_out.data() + size_t(si) * size_t(H),
                            h_sub.data() + size_t(self_idx) * size_t(H), size_t(H) * sizeof(float));
                const float *c_ptr = p1.data() + size_t(self_idx) * size_t(3 * conv_n) + conv_n;
                for (int ch = 0; ch < conv_n; ++ch) {
                    float acc = 0.0f;
                    for (int j = 0; j < lag; ++j) {
                        const int src = pos - history + j;
                        if (src < 0) continue;
                        const int idx = pos_to_s22[size_t(src)];
                        acc = std::fma(l.conv_w_f32[size_t(j) * size_t(conv_n) + size_t(ch)],
                                       p2[size_t(idx) * size_t(conv_n) + size_t(ch)], acc);
                    }
                    row_f32[ch] = acc * c_ptr[ch];
                }
                f32_to_bf16_row(row_f32, local_bf16.data() + size_t(si) * size_t(conv_n), conv_n);
            }
            Tp3Status st = sync_fullk_projection(li, Tp3StageOp::ConvOut, M_out, local_bf16.data(),
                                                 plan_.conv_shards, H, l.conv_out, ap_h,
                                                 full_out.data());
            if (st != Tp3Status::Ok) return st;
            st = run_post_op_and_ffn(li, l, h_out.data(), full_out.data(), M_out);
            if (st != Tp3Status::Ok) return st;
        }
    }

    Tp3Status dst = check_deadline(deadline, err);
    if (dst != Tp3Status::Ok) return dst;

    std::vector<float> staged(answer_slots.size() * option_ids.size(), 0.0f);
    for (size_t si = 0; si < answer_slots.size(); ++si) {
        const float *src_h =
            prune_tail ? (h_out.data() + size_t(slot_to_out[si]) * size_t(H))
                       : (h.data() + answer_slots[si] * size_t(H));
        rmsnorm(src_h, embed_norm_.data(), tmp_row.data(), H);
        for (size_t oi = 0; oi < option_ids.size(); ++oi) {
            const float dot = embed.logit(option_ids[oi], tmp_row.data(), H, embed_);
            if (!std::isfinite(dot)) {
                err = "non-finite TP3 answer logit";
                return Tp3Status::NonFinite;
            }
            staged[si * option_ids.size() + oi] = dot;
        }
    }
    if (check_deadline(deadline, err) != Tp3Status::Ok) return Tp3Status::Timeout;
    if (prime) prefix_ids_.assign(ids.begin(), ids.begin() + prefix);
    // Atomic commit on full success only (caller's `out` untouched on any failure).
    out = std::move(staged);
    return Tp3Status::Ok;
} catch (const pool::DispatchError &e) {
    err = e.what();
    return Tp3Status::Cancelled;
}

Tp3Status Tp3Model::forward_logits_burst(const std::vector<Tp3OwnerRequest> &owners, uint32_t m_cap,
                                         std::chrono::steady_clock::time_point deadline,
                                         Tp3Transport *transport,
                                         std::vector<Tp3OwnerResult> &results, std::string &err) try {
    if (!loaded_) {
        err = "Tp3Model not loaded";
        return Tp3Status::InvalidArgument;
    }
    if (!transport) {
        err = "TP3 transport is null (no silent fallback)";
        return Tp3Status::MissingTransport;
    }
    if (transport->kind() == Tp3TransportKind::TcpForbidden) {
        err = "TCP transport fallback is forbidden";
        return Tp3Status::ForbiddenTcpFallback;
    }
    if (m_cap == 0u || m_cap > kDefaultMcapRows * 4u) {
        err = "invalid m_cap";
        return Tp3Status::InvalidArgument;
    }
    if (transport->kind() != tp_cfg_.transport_kind) {
        err = "TP3 transport kind differs from configured transport";
        return Tp3Status::InvalidArgument;
    }
    Tp3Status hst = transport->check_health(tp_cfg_.rank, err);
    if (hst != Tp3Status::Ok) return hst;
    hst = check_deadline(deadline, err);
    if (hst != Tp3Status::Ok) return hst;

    // Validate owners and plan MR=12 owner-aligned batches under m_cap.
    std::vector<std::vector<size_t>> batches;
    std::vector<size_t> cur;
    uint32_t cur_padded = 0u;
    for (size_t u = 0; u < owners.size(); ++u) {
        const auto &o = owners[u];
        if (o.pre_cancelled) continue;
        const int T = int(o.ids.size());
        if (T <= 0 || T > int(tp_cfg_.max_tokens) || o.state_len < 0 || o.state_len > T ||
            int(o.question.size()) != T) {
            err = "invalid owner request in burst";
            return Tp3Status::InvalidArgument;
        }
        for (int id : o.ids)
            if (id < 0 || id >= cfg_.vocab) return Tp3Status::InvalidArgument;
        for (size_t s : o.answer_slots)
            if (s >= size_t(T)) return Tp3Status::InvalidArgument;
        for (int id : o.option_ids)
            if (id < 0 || id >= cfg_.vocab) return Tp3Status::InvalidArgument;
        if (o.answer_slots.empty() || o.option_ids.empty()) continue;
        const uint32_t padded = uint32_t(((T + kernels::kPackM - 1) / kernels::kPackM) *
                                         kernels::kPackM);
        if (padded > m_cap) {
            err = "owner padded rows exceed m_cap";
            return Tp3Status::BatchCapExceeded;
        }
        if (cur_padded + padded > m_cap && !cur.empty()) {
            batches.push_back(cur);
            cur.clear();
            cur_padded = 0u;
        }
        cur.push_back(u);
        cur_padded += padded;
    }
    if (!cur.empty()) batches.push_back(cur);

    std::vector<Tp3OwnerResult> staged(owners.size());
    for (size_t u = 0; u < owners.size(); ++u) {
        if (owners[u].pre_cancelled) staged[u].status = Tp3Status::Cancelled;
    }
    if (batches.empty()) {
        results = std::move(staged);
        return Tp3Status::Ok;
    }

    const uint32_t r = tp_cfg_.rank;
    const int H = cfg_.hidden, I = cfg_.intermediate;
    const int HD = cfg_.head_dim, NH = cfg_.heads, NKV = cfg_.kv_heads;
    const int gqa = NH / NKV;
    const int lag = cfg_.conv_l_cache;
    const int history = lag - 1;
    const int conv_n = plan_.conv_shards[r];
    const int out_n = plan_.out_shards[r];
    const int ffn_n = plan_.ffn_shards[r];
    const int qh_n = plan_.q_heads[r];
    const int qh_off = plan_.q_head_offsets[r];
    const int kv_start = plan_.kv_head_start[r];
    const int kv_cnt = plan_.kv_head_count[r];
    const int attn_k_cols[kWorldSize] = {plan_.q_heads[0] * HD, plan_.q_heads[1] * HD,
                                         plan_.q_heads[2] * HD};

    struct Span {
        size_t owner = 0;
        int base = 0;
        int count = 0;
        int padded = 0;
        std::vector<int> pos;
        std::vector<int> pos_to_local;
    };

    hst = begin_forward(*transport, err);
    if (hst != Tp3Status::Ok) return hst;
    uint32_t seq_counter = 0u;
    for (const auto &batch : batches) {
        uint32_t stage_counter = 0u;
        EmbeddingBatch embed;
        if (tp_cfg_.shard_vocab) {
            for (size_t u : batch) embed.add(owners[u].ids, owners[u].option_ids);
            hst = embed.gather(plan_, r, H, embed_, epoch_, seq_counter, *transport, deadline, err);
            if (hst != Tp3Status::Ok) return hst;
        }
        std::vector<std::vector<float>> owner_h(owners.size());
        for (size_t u : batch) {
            const int T = int(owners[u].ids.size());
            owner_h[u].resize(size_t(T) * size_t(H));
            for (int t = 0; t < T; ++t) {
                const uint16_t *erow = embed.lookup(owners[u].ids[size_t(t)], H, embed_);
                float *dst = owner_h[u].data() + size_t(t) * size_t(H);
                for (int c = 0; c < H; ++c) dst[c] = kernels::bf16_to_f32(erow[c]);
            }
        }

        std::vector<uint16_t> local_bf16, full_bf16;
        std::vector<uint32_t> ap_h, ap_local, ap_i;
        std::vector<float> local_out, full_out, p1, p2, qkvg;
        std::vector<uint8_t> wire_scratch;
        std::vector<float> tmp_row(static_cast<size_t>(std::max({H, conv_n, HD})));
        std::vector<float> kv_b, qg_b, kp, vp;
        std::vector<int> burst_keys;
        std::vector<float> burst_sc;
        std::vector<float> burst_head_out(static_cast<size_t>(HD));

        auto gemm = [&](const uint32_t *ap, const Linear &lin, float *c, int m) {
            kernels::matmul_bf16_packed_ap(ap, packed_weights_.data() + lin.packed_off, c, m, lin.n,
                                           lin.k, pool_.get());
        };

        auto sync_proj = [&](uint32_t li, Tp3StageOp op, int m, const uint16_t *local_k,
                             const int k_cols[kWorldSize], int full_k, const Linear &lin,
                             std::vector<uint32_t> &ap_dst, float *out_f32) -> Tp3Status {
            const uint32_t my_stage = stage_counter++;
            Tp3CollectiveTag tag_in{};
            tag_in.epoch = epoch_;
            tag_in.seq = seq_counter++;
            tag_in.stage_idx = my_stage;
            tag_in.layer_idx = li;
            tag_in.op = op;
            tag_in.phase = Tp3ExchangePhase::InputKAllGatherBf16;
            tag_in.wire_dtype = Tp3WireDtype::Bf16;
            tag_in.rows = uint32_t(m);
            for (uint32_t k = 0; k < kWorldSize; ++k) tag_in.rank_cols[k] = uint32_t(k_cols[k]);

            full_bf16.resize(size_t(m) * size_t(full_k));
            Tp3Status st = transport->allgather_bf16_rows(r, tag_in, local_k, full_bf16.data(),
                                                          wire_scratch, deadline, err);
            if (st != Tp3Status::Ok) return st;

            ap_dst.resize(kernels::packed_a_u32_elems(m, full_k));
            kernels::pack_a_m12k2_bf16(full_bf16.data(), ap_dst.data(), m, full_k, pool_.get());
            local_out.resize(size_t(m) * size_t(out_n));
            gemm(ap_dst.data(), lin, local_out.data(), m);

            Tp3CollectiveTag tag_out{};
            tag_out.epoch = epoch_;
            tag_out.seq = seq_counter++;
            tag_out.stage_idx = my_stage;
            tag_out.layer_idx = li;
            tag_out.op = op;
            tag_out.phase = Tp3ExchangePhase::OutputColAllGatherFp32;
            tag_out.wire_dtype = tp_cfg_.output_wire_dtype;
            tag_out.rows = uint32_t(m);
            for (uint32_t k = 0; k < kWorldSize; ++k)
                tag_out.rank_cols[k] = uint32_t(plan_.out_shards[k]);

            return transport->allgather_fp32_rows(r, tag_out, local_out.data(), out_f32,
                                                  wire_scratch, deadline, err);
        };

        const bool prune_tail = has_pruned_tail_cfg(cfg_);
        const int full_end = prune_tail ? (cfg_.layers - 2) : cfg_.layers;

        auto build_spans_for_layer = [&](int li, std::vector<Span> &spans, int &total_rows) {
            spans.clear();
            int base = 0;
            for (size_t u : batch) {
                const auto &o = owners[u];
                const int T = int(o.ids.size());
                Span sp;
                sp.owner = u;
                if (li < full_end) {
                    sp.pos.resize(size_t(T));
                    for (int t = 0; t < T; ++t) sp.pos[size_t(t)] = t;
                } else if (li == cfg_.layers - 2) {
                    std::vector<int> mark(size_t(T), 0);
                    for (size_t s : o.answer_slots) {
                        for (int p = std::max(0, int(s) - history); p <= int(s); ++p)
                            mark[size_t(p)] = 1;
                    }
                    for (int p = 0; p < T; ++p)
                        if (mark[size_t(p)]) sp.pos.push_back(p);
                } else {
                    for (size_t s : o.answer_slots) sp.pos.push_back(int(s));
                    std::sort(sp.pos.begin(), sp.pos.end());
                    sp.pos.erase(std::unique(sp.pos.begin(), sp.pos.end()), sp.pos.end());
                }
                sp.count = int(sp.pos.size());
                sp.base = base;
                sp.padded = ((sp.count + kernels::kPackM - 1) / kernels::kPackM) * kernels::kPackM;
                sp.pos_to_local.assign(size_t(T), -1);
                for (int i = 0; i < sp.count; ++i) sp.pos_to_local[size_t(sp.pos[size_t(i)])] = i;
                base += sp.padded;
                spans.push_back(std::move(sp));
            }
            total_rows = base;
        };

        auto norm_pack_spans = [&](const std::vector<Span> &spans, int total_rows,
                                   const uint16_t *norm_w) {
            full_bf16.assign(size_t(total_rows) * size_t(H), 0u);
            for (const Span &sp : spans) {
                for (int i = 0; i < sp.count; ++i) {
                    const int pos = sp.pos[size_t(i)];
                    rmsnorm(owner_h[sp.owner].data() + size_t(pos) * size_t(H), norm_w,
                            tmp_row.data(), H);
                    f32_to_bf16_row(tmp_row.data(),
                                    full_bf16.data() + size_t(sp.base + i) * size_t(H), H);
                }
            }
            ap_h.resize(kernels::packed_a_u32_elems(total_rows, H));
            kernels::pack_a_m12k2_bf16(full_bf16.data(), ap_h.data(), total_rows, H, pool_.get());
        };

        auto run_post_ffn_spans = [&](uint32_t li, const Layer &l, const std::vector<Span> &spans,
                                      int total_rows, const float *op_out) -> Tp3Status {
            for (const Span &sp : spans) {
                for (int i = 0; i < sp.count; ++i) {
                    float *rh = owner_h[sp.owner].data() + size_t(sp.pos[size_t(i)]) * size_t(H);
                    rmsnorm(op_out + size_t(sp.base + i) * size_t(H), l.post_op_norm.data(),
                            tmp_row.data(), H);
                    add_f32_inplace(rh, tmp_row.data(), H);
                }
            }
            norm_pack_spans(spans, total_rows, l.ffn_norm.data());
            ap_local.resize(kernels::packed_a_u32_elems(total_rows, ffn_n));
            kernels::ffn_swiglu_pack_a(ap_h.data(), packed_weights_.data() + l.w1.packed_off,
                                       packed_weights_.data() + l.w3.packed_off, ap_local.data(),
                                       total_rows, ffn_n, H, pool_.get());
            local_bf16.resize(size_t(total_rows) * size_t(ffn_n));
            unpack_ap_m12k2_to_bf16(ap_local.data(), local_bf16.data(), total_rows, ffn_n);
            full_out.resize(size_t(total_rows) * size_t(H));
            Tp3Status st = sync_proj(li, Tp3StageOp::FfnW2, total_rows, local_bf16.data(),
                                     plan_.ffn_shards, I, l.w2, ap_i, full_out.data());
            if (st != Tp3Status::Ok) return st;
            for (const Span &sp : spans) {
                for (int i = 0; i < sp.count; ++i) {
                    float *rh = owner_h[sp.owner].data() + size_t(sp.pos[size_t(i)]) * size_t(H);
                    rmsnorm(full_out.data() + size_t(sp.base + i) * size_t(H),
                            l.post_ffn_norm.data(), tmp_row.data(), H);
                    add_f32_inplace(rh, tmp_row.data(), H);
                }
            }
            return Tp3Status::Ok;
        };

        std::vector<Span> spans_l22;
        for (int li = 0; li < cfg_.layers; ++li) {
            Tp3Status dst = check_deadline(deadline, err);
            if (dst != Tp3Status::Ok) return dst;
            const Layer &l = layers_[size_t(li)];
            std::vector<Span> spans;
            int total_rows = 0;
            build_spans_for_layer(li, spans, total_rows);

            if (l.type == d1::LayerType::Conv) {
                const bool is_l23_pruned = (prune_tail && li == cfg_.layers - 1);
                const std::vector<Span> &in_spans = is_l23_pruned ? spans_l22 : spans;
                int in_rows = 0;
                for (const Span &sp : in_spans) in_rows = std::max(in_rows, sp.base + sp.padded);
                norm_pack_spans(in_spans, in_rows, l.op_norm.data());
                p1.resize(size_t(in_rows) * size_t(3 * conv_n));
                gemm(ap_h.data(), l.conv_in, p1.data(), in_rows);
                p2.assign(size_t(in_rows) * size_t(conv_n), 0.0f);
                for (const Span &sp : in_spans) {
                    for (int i = 0; i < sp.count; ++i) {
                        const int row = sp.base + i;
                        const float *b = p1.data() + size_t(row) * size_t(3 * conv_n);
                        const float *x = b + 2 * conv_n;
                        float *hv = p2.data() + size_t(row) * size_t(conv_n);
                        for (int ch = 0; ch < conv_n; ++ch) hv[ch] = b[ch] * x[ch];
                    }
                }
                local_bf16.assign(size_t(total_rows) * size_t(conv_n), 0u);
                for (size_t sidx = 0; sidx < spans.size(); ++sidx) {
                    const Span &sp = spans[sidx];
                    const Span &in_sp = in_spans[sidx];
                    for (int i = 0; i < sp.count; ++i) {
                        const int pos = sp.pos[size_t(i)];
                        const int self_local = in_sp.pos_to_local[size_t(pos)];
                        const int self_row = in_sp.base + self_local;
                        const float *c_ptr =
                            p1.data() + size_t(self_row) * size_t(3 * conv_n) + conv_n;
                        for (int ch = 0; ch < conv_n; ++ch) {
                            float acc = 0.0f;
                            for (int j = 0; j < lag; ++j) {
                                const int src_pos = pos - history + j;
                                if (src_pos < 0) continue;
                                const int src_local = in_sp.pos_to_local[size_t(src_pos)];
                                if (src_local < 0) continue;
                                const int src_row = in_sp.base + src_local;
                                acc = std::fma(
                                    l.conv_w_f32[size_t(j) * size_t(conv_n) + size_t(ch)],
                                    p2[size_t(src_row) * size_t(conv_n) + size_t(ch)], acc);
                            }
                            tmp_row[size_t(ch)] = acc * c_ptr[ch];
                        }
                        f32_to_bf16_row(tmp_row.data(),
                                        local_bf16.data() + size_t(sp.base + i) * size_t(conv_n),
                                        conv_n);
                    }
                }
                full_out.resize(size_t(total_rows) * size_t(H));
                Tp3Status st = sync_proj(uint32_t(li), Tp3StageOp::ConvOut, total_rows,
                                         local_bf16.data(), plan_.conv_shards, H, l.conv_out, ap_h,
                                         full_out.data());
                if (st != Tp3Status::Ok) return st;
                st = run_post_ffn_spans(uint32_t(li), l, spans, total_rows, full_out.data());
                if (st != Tp3Status::Ok) return st;
            } else {
                const bool full = (l.type == d1::LayerType::Full);
                const bool is_l22_pruned = (prune_tail && li == cfg_.layers - 2);
                const int local_q_cols = qh_n * HD;
                local_bf16.assign(size_t(total_rows) * size_t(local_q_cols), 0u);
                const float scale = 1.0f / std::sqrt(float(HD));

                if (is_l22_pruned) {
                    spans_l22 = spans;
                    // K/V over full T per owner; Q/Gate over S_22 spans.
                    std::vector<Span> full_spans;
                    int kv_total_rows = 0;
                    build_spans_for_layer(-1, full_spans, kv_total_rows);
                    norm_pack_spans(full_spans, kv_total_rows, l.op_norm.data());
                    kv_b.resize(size_t(kv_total_rows) * size_t(2 * kv_cnt * HD));
                    gemm(ap_h.data(), l.kv, kv_b.data(), kv_total_rows);

                    norm_pack_spans(spans, total_rows, l.op_norm.data());
                    const int qg_stride = qh_n * HD + qh_n;
                    qg_b.resize(size_t(total_rows) * size_t(qg_stride));
                    gemm(ap_h.data(), l.qg, qg_b.data(), total_rows);

                    for (size_t sidx = 0; sidx < spans.size(); ++sidx) {
                        const Span &sp = spans[sidx];
                        const Span &fsp = full_spans[sidx];
                        const auto &o = owners[sp.owner];
                        const int T_u = fsp.count;
                        kp.resize(size_t(kv_cnt) * size_t(T_u) * size_t(HD));
                        vp.resize(size_t(kv_cnt) * size_t(T_u) * size_t(HD));
                        for (int t = 0; t < T_u; ++t) {
                            const float *k_row =
                                kv_b.data() + size_t(fsp.base + t) * size_t(2 * kv_cnt * HD);
                            const float *v_row = k_row + kv_cnt * HD;
                            for (int lkh = 0; lkh < kv_cnt; ++lkh) {
                                float *kd = kp.data() + size_t(lkh) * size_t(T_u) * size_t(HD) +
                                            size_t(t) * size_t(HD);
                                rmsnorm(k_row + size_t(lkh) * size_t(HD), l.k_norm.data(), kd, HD);
                                rope(kd, t, true);
                                std::memcpy(vp.data() + size_t(lkh) * size_t(T_u) * size_t(HD) +
                                                size_t(t) * size_t(HD),
                                            v_row + size_t(lkh) * size_t(HD),
                                            size_t(HD) * sizeof(float));
                            }
                        }
                        burst_keys.resize(static_cast<size_t>(T_u));
                        burst_sc.resize(static_cast<size_t>(T_u));
                        for (int i = 0; i < sp.count; ++i) {
                            const int pos = sp.pos[size_t(i)];
                            float *q_row = qg_b.data() + size_t(sp.base + i) * size_t(qg_stride);
                            float *g_row = q_row + qh_n * HD;
                            for (int lh = 0; lh < qh_n; ++lh) {
                                float *qh_p = q_row + size_t(lh) * size_t(HD);
                                rmsnorm(qh_p, l.q_norm.data(), tmp_row.data(), HD);
                                std::memcpy(qh_p, tmp_row.data(), size_t(HD) * sizeof(float));
                                rope(qh_p, pos, true);
                                g_row[lh] = sigmoid_f32(g_row[lh]);
                            }
                            int nk = 0;
                            for (int kv = 0; kv < T_u; ++kv) {
                                if (d1::attention_allows(d1::LayerType::Full, size_t(pos),
                                                         size_t(kv), size_t(o.state_len),
                                                         o.question.data(), cfg_.sliding_window))
                                    burst_keys[size_t(nk++)] = kv;
                            }
                            if (nk == 0) return Tp3Status::NonFinite;
                            for (int lh = 0; lh < qh_n; ++lh) {
                                const int local_kh = ((qh_off + lh) / gqa) - kv_start;
                                const float *qvec = q_row + size_t(lh) * size_t(HD);
                                const float *kh_p =
                                    kp.data() + size_t(local_kh) * size_t(T_u) * size_t(HD);
                                const float *vh_p =
                                    vp.data() + size_t(local_kh) * size_t(T_u) * size_t(HD);
                                for (int j = 0; j < nk; ++j)
                                    burst_sc[size_t(j)] =
                                        dot_head_exact(
                                            qvec, kh_p + size_t(burst_keys[size_t(j)]) * size_t(HD),
                                            HD) *
                                        scale;
                                bool bad = false;
                                softmax_gate_row(burst_sc.data(), nk, g_row[lh], bad);
                                if (bad) return Tp3Status::NonFinite;
                                v_weighted_sum_exact(burst_sc.data(), burst_keys.data(), nk, vh_p,
                                                     HD, burst_head_out.data());
                                f32_to_bf16_row(burst_head_out.data(),
                                                local_bf16.data() +
                                                    size_t(sp.base + i) * size_t(local_q_cols) +
                                                    size_t(lh) * size_t(HD),
                                                HD);
                            }
                        }
                    }
                } else {
                    norm_pack_spans(spans, total_rows, l.op_norm.data());
                    const int qkvg_stride = qh_n * HD + 2 * kv_cnt * HD + qh_n;
                    qkvg.resize(size_t(total_rows) * size_t(qkvg_stride));
                    gemm(ap_h.data(), l.qkvg, qkvg.data(), total_rows);

                    for (const Span &sp : spans) {
                        const auto &o = owners[sp.owner];
                        const int T_u = sp.count;
                        kp.resize(size_t(kv_cnt) * size_t(T_u) * size_t(HD));
                        vp.resize(size_t(kv_cnt) * size_t(T_u) * size_t(HD));
                        for (int i = 0; i < T_u; ++i) {
                            const int pos = sp.pos[size_t(i)];
                            float *base = qkvg.data() + size_t(sp.base + i) * size_t(qkvg_stride);
                            float *q_row = base;
                            float *k_row = base + qh_n * HD;
                            const float *v_row = k_row + kv_cnt * HD;
                            float *g_row = base + qh_n * HD + 2 * kv_cnt * HD;
                            for (int lh = 0; lh < qh_n; ++lh) {
                                float *qh_p = q_row + size_t(lh) * size_t(HD);
                                rmsnorm(qh_p, l.q_norm.data(), tmp_row.data(), HD);
                                std::memcpy(qh_p, tmp_row.data(), size_t(HD) * sizeof(float));
                                rope(qh_p, pos, full);
                                g_row[lh] = sigmoid_f32(g_row[lh]);
                            }
                            for (int lkh = 0; lkh < kv_cnt; ++lkh) {
                                float *kd = kp.data() + size_t(lkh) * size_t(T_u) * size_t(HD) +
                                            size_t(i) * size_t(HD);
                                rmsnorm(k_row + size_t(lkh) * size_t(HD), l.k_norm.data(), kd, HD);
                                rope(kd, pos, full);
                                std::memcpy(vp.data() + size_t(lkh) * size_t(T_u) * size_t(HD) +
                                                size_t(i) * size_t(HD),
                                            v_row + size_t(lkh) * size_t(HD),
                                            size_t(HD) * sizeof(float));
                            }
                        }
                        burst_keys.resize(static_cast<size_t>(T_u));
                        burst_sc.resize(static_cast<size_t>(T_u));
                        for (int i = 0; i < T_u; ++i) {
                            const int pos = sp.pos[size_t(i)];
                            const float *base =
                                qkvg.data() + size_t(sp.base + i) * size_t(qkvg_stride);
                            const float *g_row = base + qh_n * HD + 2 * kv_cnt * HD;
                            int nk = 0;
                            for (int kv = 0; kv < T_u; ++kv) {
                                if (d1::attention_allows(l.type, size_t(pos),
                                                         size_t(sp.pos[size_t(kv)]),
                                                         size_t(o.state_len), o.question.data(),
                                                         cfg_.sliding_window))
                                    burst_keys[size_t(nk++)] = kv;
                            }
                            if (nk == 0) return Tp3Status::NonFinite;
                            for (int lh = 0; lh < qh_n; ++lh) {
                                const int local_kh = ((qh_off + lh) / gqa) - kv_start;
                                const float *qvec = base + size_t(lh) * size_t(HD);
                                const float *kh_p =
                                    kp.data() + size_t(local_kh) * size_t(T_u) * size_t(HD);
                                const float *vh_p =
                                    vp.data() + size_t(local_kh) * size_t(T_u) * size_t(HD);
                                for (int j = 0; j < nk; ++j)
                                    burst_sc[size_t(j)] =
                                        dot_head_exact(
                                            qvec, kh_p + size_t(burst_keys[size_t(j)]) * size_t(HD),
                                            HD) *
                                        scale;
                                bool bad = false;
                                softmax_gate_row(burst_sc.data(), nk, g_row[lh], bad);
                                if (bad) return Tp3Status::NonFinite;
                                v_weighted_sum_exact(burst_sc.data(), burst_keys.data(), nk, vh_p,
                                                     HD, burst_head_out.data());
                                f32_to_bf16_row(burst_head_out.data(),
                                                local_bf16.data() +
                                                    size_t(sp.base + i) * size_t(local_q_cols) +
                                                    size_t(lh) * size_t(HD),
                                                HD);
                            }
                        }
                    }
                }
                full_out.resize(size_t(total_rows) * size_t(H));
                Tp3Status st = sync_proj(uint32_t(li), Tp3StageOp::AttnOProj, total_rows,
                                         local_bf16.data(), attn_k_cols, H, l.o_proj, ap_h,
                                         full_out.data());
                if (st != Tp3Status::Ok) return st;
                st = run_post_ffn_spans(uint32_t(li), l, spans, total_rows, full_out.data());
                if (st != Tp3Status::Ok) return st;
            }
        }

        // Compute final logits per active owner in this batch.
        for (size_t u : batch) {
            const auto &o = owners[u];
            staged[u].logits.assign(o.answer_slots.size() * o.option_ids.size(), 0.0f);
            for (size_t si = 0; si < o.answer_slots.size(); ++si) {
                const float *src_h = owner_h[u].data() + o.answer_slots[si] * size_t(H);
                rmsnorm(src_h, embed_norm_.data(), tmp_row.data(), H);
                for (size_t oi = 0; oi < o.option_ids.size(); ++oi) {
                    const float dot = embed.logit(o.option_ids[oi], tmp_row.data(), H, embed_);
                    if (!std::isfinite(dot)) {
                        err = "non-finite burst answer logit";
                        return Tp3Status::NonFinite;
                    }
                    staged[u].logits[si * o.option_ids.size() + oi] = dot;
                }
            }
            staged[u].status = Tp3Status::Ok;
        }
    }

    if (check_deadline(deadline, err) != Tp3Status::Ok) return Tp3Status::Timeout;
    results = std::move(staged);
    return Tp3Status::Ok;
} catch (const pool::DispatchError &e) {
    err = e.what();
    return Tp3Status::Cancelled;
}

} // namespace hm::tp3
