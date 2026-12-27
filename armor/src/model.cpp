#include "model.hpp"
#include "json.hpp"
#include "kernels.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <immintrin.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hm::d1 {

namespace {

std::string read_text_file(const std::string &path, bool &ok) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { ok = false; return {}; }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    ok = true;
    return s;
}

inline float sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    float e = std::exp(x);
    return e / (1.0f + e);
}

inline __m512 exp512(__m512 x) {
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
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

// Convert a contiguous FP32 slice of length `count` (even) to BF16 and write into row `r` of
// strip `ap_strip` starting at pair index `kp_base`.
inline void pack_f32_slice_to_ap(const float *src, uint32_t *ap_strip, int kp_base, int r,
                                 int count) {
    const int k_pairs = (count + 1) / 2;
    int kp = 0;
    alignas(32) uint32_t tmp[8];
    for (; kp + 8 <= k_pairs; kp += 8) {
        __m256i b = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(src + kp * 2)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), b);
        for (int j = 0; j < 8; ++j)
            ap_strip[size_t(kp_base + kp + j) * size_t(kernels::kPackM) + r] = tmp[j];
    }
    for (; kp < k_pairs; ++kp) {
        uint16_t b0 = kernels::f32_to_bf16(src[kp * 2]);
        uint16_t b1 = (kp * 2 + 1 < count) ? kernels::f32_to_bf16(src[kp * 2 + 1]) : 0u;
        ap_strip[size_t(kp_base + kp) * size_t(kernels::kPackM) + r] =
            uint32_t(b0) | (uint32_t(b1) << 16);
    }
}

// Convert one FP32 row of length `dim` (even) to BF16 and write into row `r` of strip `ap_strip`.
inline void pack_f32_row_to_ap(const float *src, uint32_t *ap_strip, int r, int dim) {
    pack_f32_slice_to_ap(src, ap_strip, 0, r, dim);
}

inline void zero_ap_slice_tail_rows(uint32_t *ap_strip, int kp_base, int rows, int count) {
    if (rows >= kernels::kPackM) return;
    const int k_pairs = (count + 1) / 2;
    for (int kp = 0; kp < k_pairs; ++kp) {
        uint32_t *cell = ap_strip + size_t(kp_base + kp) * size_t(kernels::kPackM);
        for (int r = rows; r < kernels::kPackM; ++r) cell[r] = 0u;
    }
}

inline void zero_ap_tail_rows(uint32_t *ap_strip, int rows, int dim) {
    zero_ap_slice_tail_rows(ap_strip, 0, rows, dim);
}

// Dot 4 query heads of length 128 against one shared key vector (4x less K bandwidth).
inline void dot4_hd128(const float *q0, const float *q1, const float *q2, const float *q3,
                       const float *kk, float out[4]) {
    __m512 a0 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
    for (int i = 0; i < 128; i += 32) {
        __m512 k0 = _mm512_loadu_ps(kk + i);
        __m512 k1 = _mm512_loadu_ps(kk + i + 16);
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + i), k0, a0);
        b0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + i + 16), k1, b0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + i), k0, a1);
        b1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + i + 16), k1, b1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + i), k0, a2);
        b2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + i + 16), k1, b2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + i), k0, a3);
        b3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + i + 16), k1, b3);
    }
    out[0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
    out[1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
    out[2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
    out[3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
}

size_t request_slot_bytes(const RequestPrefixSlot &s) {
    return s.tokens.size() * sizeof(int) +
           (s.hidden.size() + s.qkvg.size() + s.conv_tail[0].size() + s.conv_tail[1].size()) *
               sizeof(float);
}

void release_request_slot(RequestPrefixSlot &s) {
    std::vector<int>().swap(s.tokens);
    std::vector<float>().swap(s.hidden);
    std::vector<float>().swap(s.qkvg);
    std::vector<float>().swap(s.conv_tail[0]);
    std::vector<float>().swap(s.conv_tail[1]);
    s.last_use = 0;
    s.valid = false;
}

} // namespace

template <typename T>
bool HugeBuf<T>::resize(size_t n) {
    clear();
    if (n == 0) return true;
    const size_t raw = n * sizeof(T);
    const size_t align = 2u * 1024u * 1024u;
    const size_t padded = ((raw + align - 1u) / align) * align;
    void *p = nullptr;
    if (::posix_memalign(&p, align, padded) != 0 || !p) return false;
    (void)::madvise(p, padded, MADV_HUGEPAGE);
    ptr = static_cast<T *>(p);
    count = n;
    return true;
}

template struct HugeBuf<uint16_t>;
template struct HugeBuf<uint32_t>;

Model::~Model() { unload(); }

void Model::unload() {
    pool_.reset();
    scores_thread_stride_ = 0;
    keys_thread_stride_ = 0;
    if (map_) {
        if (locked_) ::munlock(map_, map_size_);
        ::munmap(map_, map_size_);
        map_ = nullptr;
        map_size_ = 0;
        locked_ = false;
    }
    h_.clear(); hn_.clear(); p1_.clear(); p2_.clear();
    qkvg_.clear(); kv_buf_.clear(); qg_buf_.clear();
    k_pack_.clear(); v_pack_.clear(); scores_.clear();
    h_sub_.clear(); h_out_.clear();
    keys_.clear(); ap_h_.clear(); ap_i_.clear();
    full_cos_.clear(); full_sin_.clear(); sliding_cos_.clear(); sliding_sin_.clear();
    packed_weights_.clear();
    layers_.clear();
    header_.tensors.clear();
    header_.data_base = 0;
    st_ = nullptr;
    seen_.clear();
    embed_ = nullptr;
    embed_norm_ = nullptr;
}

bool valid_parameters(const Config &cfg) {
    return cfg.vocab > 0 && cfg.sliding_window > 0 && cfg.d1_set_size >= 2 &&
           cfg.d1_set_size <= 128 && cfg.norm_eps > 0 && std::isfinite(cfg.norm_eps) &&
           cfg.full_partial > 0 && cfg.full_partial <= 1 &&
           cfg.full_theta > 0 && std::isfinite(cfg.full_theta) &&
           cfg.sliding_theta > 0 && std::isfinite(cfg.sliding_theta) &&
           cfg.temp > 0 && std::isfinite(cfg.temp);
}

bool load_config(const std::string &dir, Config &cfg, std::string &err) {
    cfg = {};
    bool ok = false;
    std::string raw = read_text_file(dir + "/config.json", ok);
    if (!ok) { err = "cannot read config.json"; return false; }
    json::Value root;
    try {
        auto dimension = [](const json::Value &v) {
            const int64_t n = v.integer();
            if (n <= 0 || n > INT32_MAX) throw std::runtime_error("invalid config dimension");
            return int(n);
        };
        root = json::parse(raw);
        const json::Value &tc = root.at("text_config");
        cfg.hidden = dimension(tc.at("hidden_size"));
        cfg.intermediate = dimension(tc.at("intermediate_size"));
        cfg.vocab = dimension(tc.at("vocab_size"));
        cfg.layers = dimension(tc.at("num_hidden_layers"));
        cfg.heads = dimension(tc.at("num_attention_heads"));
        cfg.kv_heads = dimension(tc.at("num_key_value_heads"));
        cfg.head_dim = dimension(tc.at("head_dim"));
        cfg.sliding_window = dimension(tc.at("sliding_window"));
        cfg.conv_l_cache = dimension(tc.at("conv_L_cache"));
        cfg.norm_eps = tc.at("norm_eps").number();
        cfg.d1_set_size = dimension(root.at("d1_set_size"));
        if (root.at("d1_attention").string() != "set") { err = "only d1_attention=\"set\" is supported"; return false; }
        if (cfg.d1_set_size < 2 || cfg.d1_set_size > 128) { err = "invalid d1_set_size"; return false; }
        if (!tc.at("use_sandwich_norm").boolean_value() || !tc.at("tie_word_embeddings").boolean_value()) {
            err = "unsupported d1-2B config (sandwich norm / tied embeddings required)";
            return false;
        }
        const json::Value &lt = tc.at("layer_types");
        if (lt.kind != json::Value::Kind::Array || int(lt.array.size()) != cfg.layers) {
            err = "layer_types length mismatch";
            return false;
        }
        cfg.layer_types.clear();
        for (const auto &v : lt.array) {
            std::string_view s = v.string();
            if (s == "conv") cfg.layer_types.push_back(LayerType::Conv);
            else if (s == "sliding_attention") cfg.layer_types.push_back(LayerType::Sliding);
            else if (s == "full_attention") cfg.layer_types.push_back(LayerType::Full);
            else { err = "unknown layer type"; return false; }
        }
        const json::Value &rope = tc.at("rope_parameters");
        const json::Value &full = rope.at("full_attention");
        const json::Value &slide = rope.at("sliding_attention");
        cfg.full_theta = full.at("rope_theta").number();
        cfg.full_partial = full.find("partial_rotary_factor") ? full.at("partial_rotary_factor").number() : 1.0;
        cfg.sliding_theta = slide.at("rope_theta").number();
        if (full.find("rope_type") && full.at("rope_type").string() != "default") {
            err = "unsupported full rope type"; return false;
        }
        if (slide.find("rope_type") && slide.at("rope_type").string() != "default") {
            err = "unsupported sliding rope type"; return false;
        }
    } catch (const std::exception &e) {
        err = std::string("config.json: ") + e.what();
        return false;
    }
    if (cfg.hidden != 2048 || cfg.intermediate != 7680 || cfg.layers != 24 ||
        cfg.heads != 16 || cfg.kv_heads != 4 || cfg.head_dim != 128 ||
        cfg.conv_l_cache != 7 || cfg.hidden != cfg.heads * cfg.head_dim) {
        err = "config shapes do not match the supported d1-2B text tower";
        return false;
    }
    bool cal_ok = false;
    std::string cal = read_text_file(dir + "/calibration.json", cal_ok);
    if (cal_ok) {
        try {
            json::Value c = json::parse(cal);
            if (c.find("default")) cfg.temp = c.at("default").number();
        } catch (const std::exception &e) {
            err = std::string("calibration.json: ") + e.what();
            return false;
        }
    }
    if (!valid_parameters(cfg)) { err = "invalid model parameters or calibration"; return false; }
    return true;
}

bool Model::map_file(const std::string &path, std::string &err) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { err = "cannot open " + path; return false; }
    struct stat st {};
    if (::fstat(fd, &st) != 0) { ::close(fd); err = "fstat failed"; return false; }
    map_size_ = size_t(st.st_size);
    map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; err = "mmap failed for " + path; return false; }
    return true;
}

const uint16_t *Model::tensor(const std::string &name, std::initializer_list<int> shape,
                              std::string &err) {
    auto it = st_->tensors.find(name);
    if (it == st_->tensors.end()) { err = "missing tensor " + name; return nullptr; }
    const st::Tensor &t = it->second;
    if (t.dtype != "BF16") { err = "tensor is not BF16: " + name; return nullptr; }
    if (t.shape.size() != shape.size()) { err = "shape rank mismatch: " + name; return nullptr; }
    size_t i = 0;
    for (int want : shape) {
        if (t.shape[i] != uint64_t(want)) { err = "shape mismatch: " + name; return nullptr; }
        ++i;
    }
    seen_.insert(name);
    return reinterpret_cast<const uint16_t *>(
        static_cast<const uint8_t *>(map_) + header_.data_base + t.begin);
}

bool Model::load_weights(std::string &err) {
    const std::string prefix = "model.language_model.";
    embed_ = tensor(prefix + "embed_tokens.weight", {cfg_.vocab, cfg_.hidden}, err);
    if (!embed_) return false;
    embed_norm_ = tensor(prefix + "embedding_norm.weight", {cfg_.hidden}, err);
    if (!embed_norm_) return false;
    layers_.resize(size_t(cfg_.layers));
    for (int i = 0; i < cfg_.layers; ++i) {
        const std::string lp = prefix + "layers." + std::to_string(i) + ".";
        Layer &l = layers_[size_t(i)];
        l.type = cfg_.layer_types[size_t(i)];
        l.op_norm = tensor(lp + "operator_norm.weight", {cfg_.hidden}, err);
        l.post_op_norm = tensor(lp + "post_operator_norm.weight", {cfg_.hidden}, err);
        l.ffn_norm = tensor(lp + "ffn_norm.weight", {cfg_.hidden}, err);
        l.post_ffn_norm = tensor(lp + "post_ffn_norm.weight", {cfg_.hidden}, err);
        l.w1 = {tensor(lp + "feed_forward.w1.weight", {cfg_.intermediate, cfg_.hidden}, err), cfg_.intermediate, cfg_.hidden};
        l.w2 = {tensor(lp + "feed_forward.w2.weight", {cfg_.hidden, cfg_.intermediate}, err), cfg_.hidden, cfg_.intermediate};
        l.w3 = {tensor(lp + "feed_forward.w3.weight", {cfg_.intermediate, cfg_.hidden}, err), cfg_.intermediate, cfg_.hidden};
        if (!l.op_norm || !l.post_op_norm || !l.ffn_norm || !l.post_ffn_norm ||
            !l.w1.w || !l.w2.w || !l.w3.w) return false;
        if (l.type == LayerType::Conv) {
            l.conv_in = {tensor(lp + "conv.in_proj.weight", {3 * cfg_.hidden, cfg_.hidden}, err), 3 * cfg_.hidden, cfg_.hidden};
            l.conv_out = {tensor(lp + "conv.out_proj.weight", {cfg_.hidden, cfg_.hidden}, err), cfg_.hidden, cfg_.hidden};
            l.conv_w = tensor(lp + "conv.conv.weight", {cfg_.hidden, 1, cfg_.conv_l_cache}, err);
            if (!l.conv_in.w || !l.conv_out.w || !l.conv_w) return false;
        } else {
            l.q_proj = {tensor(lp + "self_attn.q_proj.weight", {cfg_.hidden, cfg_.hidden}, err), cfg_.hidden, cfg_.hidden};
            l.k_proj = {tensor(lp + "self_attn.k_proj.weight", {cfg_.kv_heads * cfg_.head_dim, cfg_.hidden}, err), cfg_.kv_heads * cfg_.head_dim, cfg_.hidden};
            l.v_proj = {tensor(lp + "self_attn.v_proj.weight", {cfg_.kv_heads * cfg_.head_dim, cfg_.hidden}, err), cfg_.kv_heads * cfg_.head_dim, cfg_.hidden};
            l.o_proj = {tensor(lp + "self_attn.o_proj.weight", {cfg_.hidden, cfg_.hidden}, err), cfg_.hidden, cfg_.hidden};
            l.gate_proj = {tensor(lp + "self_attn.gate_proj.weight", {cfg_.heads, cfg_.hidden}, err), cfg_.heads, cfg_.hidden};
            l.q_norm = tensor(lp + "self_attn.q_norm.weight", {cfg_.head_dim}, err);
            l.k_norm = tensor(lp + "self_attn.k_norm.weight", {cfg_.head_dim}, err);
            if (!l.q_proj.w || !l.k_proj.w || !l.v_proj.w || !l.o_proj.w || !l.gate_proj.w ||
                !l.q_norm || !l.k_norm) return false;
        }
    }
    for (const auto &kv : header_.tensors) {
        if (kv.first.rfind(prefix, 0) == 0) {
            if (seen_.find(kv.first) == seen_.end()) {
                err = "unexpected text tensor " + kv.first;
                return false;
            }
        }
    }
    return true;
}

hm_armor_status_t Model::load(const std::string &model_dir, int threads, bool mlock_weights,
                              int max_tokens, std::string &err) try {
    unload();
    if (threads < 1 || threads > int(pool::BoundedSpinBarrier::kMaxParticipants)) {
        err = "invalid Armor thread count";
        return HM_ARMOR_ERR_INVALID;
    }
    threads_ = threads;
    max_tokens_ = std::max(16, max_tokens);
    if (!load_config(model_dir, cfg_, err)) return HM_ARMOR_ERR_LOAD;
    seen_.clear();

    std::string st_path = model_dir + "/model.safetensors";
    if (!st::read_header(st_path, header_, err)) return HM_ARMOR_ERR_LOAD;
    st_ = &header_;
    if (!map_file(st_path, err)) { st_ = nullptr; return HM_ARMOR_ERR_IO; }
    if (header_.file_size != map_size_) {
        err = "safetensors size changed during load";
        unload();
        return HM_ARMOR_ERR_IO;
    }
    if (mlock_weights) {
        if (::mlock(map_, map_size_) != 0) {
            err = "mlock failed (raise RLIMIT_MEMLOCK or disable mlock_weights)";
            unload();
            return HM_ARMOR_ERR_IO;
        }
        locked_ = true;
    } else {
        ::madvise(map_, map_size_, MADV_WILLNEED);
    }
    if (!load_weights(err)) { st_ = nullptr; unload(); return HM_ARMOR_ERR_LOAD; }
    st_ = nullptr;

    // Pack all text-tower linear matrices into bit-exact N32_K2 layout.
    // Fused projections ([q, k, v, gate] or [k, v] + [q, gate]) pack directly across slices
    // with zero inter-slice padding.
    struct PackJob {
        kernels::WeightSlice slices[4];
        size_t n_slices;
        size_t dst_off;
        int k;
    };
    std::vector<PackJob> jobs;
    jobs.reserve(size_t(cfg_.layers) * 6u);
    size_t total_packed = 0;
    auto push_lin = [&](Linear &lin) {
        lin.packed_off = total_packed;
        PackJob j{};
        j.slices[0] = {lin.w, lin.n};
        j.n_slices = 1;
        j.dst_off = total_packed;
        j.k = lin.k;
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(lin.n, lin.k);
    };
    auto push_concat = [&](Linear &dst, std::initializer_list<const Linear *> srcs, int k) {
        PackJob j{};
        int total_n = 0;
        for (const Linear *s : srcs) {
            j.slices[j.n_slices++] = {s->w, s->n};
            total_n += s->n;
        }
        j.dst_off = total_packed;
        j.k = k;
        dst = {nullptr, total_n, k, total_packed};
        jobs.push_back(j);
        total_packed += kernels::packed_bf16_elems(total_n, k);
    };
    const int H = cfg_.hidden;
    const int KV = cfg_.kv_heads * cfg_.head_dim;
    const int NH = cfg_.heads;
    const bool has_pruned_tail =
        cfg_.layers >= 2 && layers_[size_t(cfg_.layers - 1)].type == LayerType::Conv &&
        layers_[size_t(cfg_.layers - 2)].type == LayerType::Full;
    for (int i = 0; i < cfg_.layers; ++i) {
        Layer &l = layers_[size_t(i)];
        push_lin(l.w1);
        push_lin(l.w2);
        push_lin(l.w3);
        if (l.type == LayerType::Conv) {
            push_lin(l.conv_in);
            push_lin(l.conv_out);
            const int L = cfg_.conv_l_cache;
            l.conv_w_f32.resize(size_t(L) * size_t(H));
            for (int j = 0; j < L; ++j) {
                float *dst = l.conv_w_f32.data() + size_t(j) * size_t(H);
                for (int ch = 0; ch < H; ++ch)
                    dst[ch] = kernels::bf16_to_f32(l.conv_w[size_t(ch) * size_t(L) + size_t(j)]);
            }
        } else if (has_pruned_tail && i == cfg_.layers - 2) {
            push_concat(l.kv, {&l.k_proj, &l.v_proj}, H);
            push_concat(l.qg, {&l.q_proj, &l.gate_proj}, H);
            push_lin(l.o_proj);
        } else {
            push_concat(l.qkvg, {&l.q_proj, &l.k_proj, &l.v_proj, &l.gate_proj}, H);
            push_lin(l.o_proj);
        }
    }
    if (!packed_weights_.resize(total_packed)) {
        err = "out of memory allocating packed weights";
        unload();
        return HM_ARMOR_ERR_IO;
    }
    pool::PoolConfig pcfg;
    pcfg.num_threads = uint32_t(threads_);
    pcfg.pin_threads = false;
    if (const char *pin = std::getenv("HALOMESH_ARMOR_PIN_CORES"); pin && std::strcmp(pin, "1") == 0) {
        pcfg.pin_threads = true;
    }
    if (pool::PersistentThreadPool::create(pcfg, pool_, err) != pool::PoolStatus::Ok) {
        unload();
        return HM_ARMOR_ERR_LOAD;
    }
    pool_->parallel_for_checked(int(jobs.size()), [&](int /*tid*/, int begin, int end) {
        for (int idx = begin; idx < end; ++idx) {
            const PackJob &j = jobs[size_t(idx)];
            kernels::pack_bf16_concat_n32k2(j.slices, j.n_slices,
                                            packed_weights_.data() + j.dst_off, j.k);
        }
    });

    // Precompute exact RoPE cos/sin tables for all positions 0..max_tokens-1.
    const int half = cfg_.head_dim / 2;
    const int full_angles = int(cfg_.full_partial * cfg_.head_dim) / 2;
    std::vector<double> full_inv(size_t(half), 0.0), slide_inv(size_t(half), 0.0);
    for (int i = 0; i < full_angles; ++i)
        full_inv[size_t(i)] = 1.0 / std::pow(cfg_.full_theta, (2.0 * i) / cfg_.head_dim);
    for (int i = 0; i < half; ++i)
        slide_inv[size_t(i)] = 1.0 / std::pow(cfg_.sliding_theta, (2.0 * i) / cfg_.head_dim);

    full_cos_.resize(size_t(max_tokens_) * size_t(half));
    full_sin_.resize(size_t(max_tokens_) * size_t(half));
    sliding_cos_.resize(size_t(max_tokens_) * size_t(half));
    sliding_sin_.resize(size_t(max_tokens_) * size_t(half));
    for (int pos = 0; pos < max_tokens_; ++pos) {
        for (int i = 0; i < half; ++i) {
            double ff = double(pos) * full_inv[size_t(i)];
            full_cos_[size_t(pos) * size_t(half) + size_t(i)] = float(std::cos(ff));
            full_sin_[size_t(pos) * size_t(half) + size_t(i)] = float(std::sin(ff));
            double sf = double(pos) * slide_inv[size_t(i)];
            sliding_cos_[size_t(pos) * size_t(half) + size_t(i)] = float(std::cos(sf));
            sliding_sin_[size_t(pos) * size_t(half) + size_t(i)] = float(std::sin(sf));
        }
    }

    const size_t T = size_t(max_tokens_);
    const size_t Hs = size_t(cfg_.hidden);
    h_.resize(T * Hs);
    hn_.resize(T * Hs);
    p1_.resize(T * size_t(3 * cfg_.hidden));
    p2_.resize(T * Hs);
    qkvg_.resize(T * size_t(H + 2 * KV + NH));
    kv_buf_.resize(T * size_t(2 * KV));
    qg_buf_.resize(T * size_t(H + NH));
    k_pack_.resize(size_t(cfg_.kv_heads) * T * size_t(cfg_.head_dim));
    v_pack_.resize(size_t(cfg_.kv_heads) * T * size_t(cfg_.head_dim));
    h_sub_.resize(T * Hs);
    h_out_.resize(T * Hs);
    scores_thread_stride_ = ((T * 4u + 15u) / 16u) * 16u;
    keys_thread_stride_ = ((T + 15u) / 16u) * 16u;
    scores_.resize(scores_thread_stride_ * size_t(std::max(threads_, 1)));
    keys_.resize(keys_thread_stride_ * size_t(std::max(threads_, 1)));
    slot_to_out_.reserve(HM_ARMOR_MAX_QUESTIONS);
    s_out_.reserve(HM_ARMOR_MAX_QUESTIONS);
    pos_to_s22_.reserve(T);
    s_22_.reserve(HM_ARMOR_MAX_QUESTIONS * cfg_.conv_l_cache);
    ap_h_.resize(kernels::packed_a_u32_elems(max_tokens_, cfg_.hidden));
    if (!ap_i_.resize(kernels::packed_a_u32_elems(max_tokens_, cfg_.intermediate))) {
        err = "out of memory allocating packed FFN activations";
        unload();
        return HM_ARMOR_ERR_IO;
    }
    return HM_ARMOR_OK;
} catch (const pool::DispatchError &e) {
    err = e.what();
    unload();
    return HM_ARMOR_ERR_LOAD;
}

bool Model::check_deadline(std::chrono::steady_clock::time_point deadline, std::string &err) {
    if (std::chrono::steady_clock::now() > deadline) {
        err = "armor timeout budget exceeded";
        return false;
    }
    return true;
}

void Model::rmsnorm(const float *x, const uint16_t *w, float *y, int dim) const {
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
    float scale = 1.0f / std::sqrt(ss / float(dim) + float(cfg_.norm_eps));
    __m512 vscale = _mm512_set1_ps(scale);
    i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m512 xx = _mm512_loadu_ps(x + i);
        __m512 ww = load_bf16_f32x16(w + i);
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(xx, vscale), ww));
    }
    for (; i < dim; ++i) y[i] = x[i] * scale * kernels::bf16_to_f32(w[i]);
}

void Model::rmsnorm_to_ap_strip(const float *x, const uint16_t *w, uint32_t *ap, int m,
                                int dim) const {
    const int strips = (m + kernels::kPackM - 1) / kernels::kPackM;
    const size_t strip_stride = kernels::packed_a_strip_stride_u32(dim);
    auto body = [&](int /*tid*/, int begin, int end) {
        alignas(64) float tmp[2048];
        for (int s = begin; s < end; ++s) {
            const int m0 = s * kernels::kPackM;
            const int rows = std::min(kernels::kPackM, m - m0);
            uint32_t *ap_strip = ap + size_t(s) * strip_stride;
            for (int r = 0; r < rows; ++r) {
                rmsnorm(x + size_t(m0 + r) * size_t(dim), w, tmp, dim);
                pack_f32_row_to_ap(tmp, ap_strip, r, dim);
            }
            zero_ap_tail_rows(ap_strip, rows, dim);
        }
    };
    pool_->parallel_for_checked(strips, body);
}

void Model::rope(float *x, int pos, bool full) const {
    const int half = cfg_.head_dim / 2;
    const float *cs = (full ? full_cos_.data() : sliding_cos_.data()) + size_t(pos) * size_t(half);
    const float *sn = (full ? full_sin_.data() : sliding_sin_.data()) + size_t(pos) * size_t(half);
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
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * cs[i] - x1 * sn[i];
        x[i + half] = x1 * cs[i] + x0 * sn[i];
    }
}

hm_armor_status_t Model::forward_logits(const std::vector<int> &ids, int state_len,
                                        const std::vector<int> &question,
                                        const std::vector<size_t> &answer_slots,
                                        const std::vector<int> &option_ids,
                                        std::chrono::steady_clock::time_point deadline,
                                        std::vector<float> &out, std::string &err, GuardTemplate &cache,
                                        int request_end) try {
    if (!pool_) { err = "model not loaded"; return HM_ARMOR_ERR_MODEL; }
    const int T = int(ids.size());
    if (T <= 0 || T > max_tokens_) { err = "prompt exceeds max_tokens"; return HM_ARMOR_ERR_INVALID; }
    if (state_len < 0 || state_len > T) { err = "invalid state length"; return HM_ARMOR_ERR_INVALID; }
    if (int(question.size()) != T) { err = "question labels must have T entries"; return HM_ARMOR_ERR_INVALID; }
    for (int id : ids) if (id < 0 || id >= cfg_.vocab) { err = "token id out of range"; return HM_ARMOR_ERR_INVALID; }
    for (size_t s : answer_slots) if (s >= size_t(T)) { err = "answer slot out of range"; return HM_ARMOR_ERR_INVALID; }
    for (int id : option_ids) if (id < 0 || id >= cfg_.vocab) { err = "option token id out of range"; return HM_ARMOR_ERR_INVALID; }
    if (!check_deadline(deadline, err)) return HM_ARMOR_ERR_TIMEOUT;

    if (answer_slots.empty() || option_ids.empty()) {
        out.clear();
        return HM_ARMOR_OK;
    }

    const int H = cfg_.hidden, I = cfg_.intermediate;
    const int HD = cfg_.head_dim, NH = cfg_.heads, NKV = cfg_.kv_heads;
    const int KV = NKV * HD;
    const int lag_count = cfg_.conv_l_cache;

    // Two causal width-7 convolutions: the first 12 suffix tokens can still
    // depend on the user text. Cache only rows beyond that receptive field.
    const int history = lag_count - 1;
    const int prefix = int(cache.prefix.size());
    const bool matches = layers_[0].type == LayerType::Conv && layers_[1].type == LayerType::Conv &&
        layers_[2].type == LayerType::Full && prefix >= history && T > prefix &&
        std::equal(cache.prefix.begin(), cache.prefix.end(), ids.begin());
    const bool same_questions = matches && ids.size() >= cache.prefix.size() + cache.suffix.size() &&
        std::equal(cache.suffix.rbegin(), cache.suffix.rend(), ids.rbegin());
    const int suffix = same_questions ? std::max(0, int(cache.suffix.size()) - 2 * history) : 0;
    const bool reuse = matches && cache.cached_rows >= prefix + suffix;

    // Reuse the causal prefix of a repeated trusted_user_request. Exact token-vector
    // equality avoids hash collisions and cross-request aliasing.
    RequestPrefixSlot *req_slot = nullptr;
    if (request_end > prefix && matches) {
        for (int i = 0; i < GuardTemplate::kRequestSlots; ++i) {
            RequestPrefixSlot &slot = cache.request_slots[i];
            if (!slot.valid || slot.tokens.empty() || slot.tokens.size() > ids.size()) continue;
            if (!std::equal(slot.tokens.begin(), slot.tokens.end(), ids.begin())) continue;
            req_slot = &slot;
            break;
        }
    }
    int first = reuse ? prefix : 0;
    if (req_slot) {
        const int req_end = int(req_slot->tokens.size());
        if (req_end <= prefix + history || req_end > T || (reuse && req_end > T - suffix)) {
            req_slot = nullptr;
        } else {
            first = req_end;
        }
    }
    const int end = reuse ? T - suffix : T;
    const int live = end - first;

    RequestPrefixSlot *save_slot = nullptr;
    int save_end = 0;
    if (!req_slot && request_end > prefix + history) {
        const int cap_end = std::min(std::min(request_end, GuardTemplate::kRequestMaxTokens), std::min(T, end));
        if (cap_end >= first + history && cap_end >= prefix + history) {
            save_end = cap_end;
            RequestPrefixSlot *victim = nullptr;
            for (int i = 0; i < GuardTemplate::kRequestSlots; ++i) {
                if (!cache.request_slots[i].valid) {
                    victim = &cache.request_slots[i];
                    break;
                }
            }
            if (!victim) {
                victim = &cache.request_slots[0];
                for (int i = 1; i < GuardTemplate::kRequestSlots; ++i)
                    if (cache.request_slots[i].last_use < victim->last_use)
                        victim = &cache.request_slots[i];
            }
            release_request_slot(*victim);
            const int qkvg_stride_tmp = H + 2 * KV + NH;
            size_t other_bytes = 0;
            for (int i = 0; i < GuardTemplate::kRequestSlots; ++i)
                if (&cache.request_slots[i] != victim)
                    other_bytes += request_slot_bytes(cache.request_slots[i]);
            const size_t needed = size_t(save_end) * (sizeof(int) + sizeof(float) * size_t(H + qkvg_stride_tmp)) +
                                  sizeof(float) * size_t(2 * history * H);
            while (other_bytes + needed > GuardTemplate::kRequestBudgetBytes) {
                RequestPrefixSlot *lru = nullptr;
                for (int i = 0; i < GuardTemplate::kRequestSlots; ++i) {
                    RequestPrefixSlot &s = cache.request_slots[i];
                    if (&s == victim || request_slot_bytes(s) == 0) continue;
                    if (!lru || !s.valid || (lru->valid && s.last_use < lru->last_use)) lru = &s;
                }
                if (!lru) break;
                other_bytes -= request_slot_bytes(*lru);
                release_request_slot(*lru);
            }
            save_slot = victim;
            save_slot->valid = false;
            save_slot->conv_tail[0].resize(size_t(history) * H);
            save_slot->conv_tail[1].resize(size_t(history) * H);
            save_slot->hidden.resize(size_t(save_end) * H);
            save_slot->qkvg.resize(size_t(save_end) * qkvg_stride_tmp);
        }
    }
    float *live_h = h_.data() + size_t(first) * H;

    // Embedding lookup into FP32 residual stream (AVX-512 vectorized).
    pool_->parallel_for_checked(live, [&](int /*tid*/, int begin, int stop) {
        for (int t = first + begin; t < first + stop; ++t) {
            const uint16_t *row = embed_ + size_t(ids[size_t(t)]) * size_t(H);
            float *dst = h_.data() + size_t(t) * size_t(H);
            int i = 0;
            for (; i + 16 <= H; i += 16) _mm512_storeu_ps(dst + i, load_bf16_f32x16(row + i));
            for (; i < H; ++i) dst[i] = kernels::bf16_to_f32(row[i]);
        }
    });

    auto gemm = [&](const uint32_t *ap, const Linear &lin, float *c, int m) {
        kernels::matmul_bf16_packed_ap(ap, packed_weights_.data() + lin.packed_off, c, m, lin.n,
                                       lin.k, pool_.get());
    };

    // Fused post-operator norm + residual add + FFN norm directly into packed A, followed by
    // fused w1+w3+SiLU+pack -> w2 -> post-FFN norm + residual add (and optional fused next op_norm).
    auto run_post_op_and_ffn = [&](const Layer &l, float *res_h, const float *op_out, int m,
                                   const uint16_t *next_op_norm = nullptr) {
        const int strips = (m + kernels::kPackM - 1) / kernels::kPackM;
        const size_t strip_stride = kernels::packed_a_strip_stride_u32(H);
        pool_->parallel_for_checked(strips, [&](int /*tid*/, int begin, int end) {
            alignas(64) float tmp[2048];
            for (int s = begin; s < end; ++s) {
                const int m0 = s * kernels::kPackM;
                const int rows = std::min(kernels::kPackM, m - m0);
                uint32_t *ap_strip = ap_h_.data() + size_t(s) * strip_stride;
                for (int r = 0; r < rows; ++r) {
                    float *rh = res_h + size_t(m0 + r) * size_t(H);
                    rmsnorm(op_out + size_t(m0 + r) * size_t(H), l.post_op_norm, tmp, H);
                    add_f32_inplace(rh, tmp, H);
                    rmsnorm(rh, l.ffn_norm, tmp, H);
                    pack_f32_row_to_ap(tmp, ap_strip, r, H);
                }
                zero_ap_tail_rows(ap_strip, rows, H);
            }
        });

        kernels::ffn_swiglu_pack_a(ap_h_.data(), packed_weights_.data() + l.w1.packed_off,
                                   packed_weights_.data() + l.w3.packed_off, ap_i_.data(), m, I, H,
                                   pool_.get());
        gemm(ap_i_.data(), l.w2, hn_.data(), m);

        if (next_op_norm) {
            pool_->parallel_for_checked(strips, [&](int /*tid*/, int begin, int end) {
                alignas(64) float tmp[2048];
                for (int s = begin; s < end; ++s) {
                    const int m0 = s * kernels::kPackM;
                    const int rows = std::min(kernels::kPackM, m - m0);
                    uint32_t *ap_strip = ap_h_.data() + size_t(s) * strip_stride;
                    for (int r = 0; r < rows; ++r) {
                        float *rh = res_h + size_t(m0 + r) * size_t(H);
                        rmsnorm(hn_.data() + size_t(m0 + r) * size_t(H), l.post_ffn_norm, tmp, H);
                        add_f32_inplace(rh, tmp, H);
                        rmsnorm(rh, next_op_norm, tmp, H);
                        pack_f32_row_to_ap(tmp, ap_strip, r, H);
                    }
                    zero_ap_tail_rows(ap_strip, rows, H);
                }
            });
        } else {
            pool_->parallel_for_checked(m, [&](int /*tid*/, int begin, int end) {
                alignas(64) float tmp[2048];
                for (int t = begin; t < end; ++t) {
                    float *rh = res_h + size_t(t) * size_t(H);
                    rmsnorm(hn_.data() + size_t(t) * size_t(H), l.post_ffn_norm, tmp, H);
                    add_f32_inplace(rh, tmp, H);
                }
            });
        }
    };

    // Fused 4-head GQA attention reading L2-resident k_pack_/v_pack_ once per group and packing
    // gated outputs directly into ap_h_ (parallelized across (strip, kv_head) with zero false sharing).
    auto run_gqa4_to_ap = [&](LayerType ltype, int m_q, const int *pos_map, const float *q_base,
                              int q_stride, int g_off) -> bool {
        const float scale = 1.0f / std::sqrt(float(HD));
        const int strips = (m_q + kernels::kPackM - 1) / kernels::kPackM;
        const size_t strip_stride = kernels::packed_a_strip_stride_u32(H);
        const int tasks = strips * NKV;
        const size_t kv_head_stride = size_t(T) * size_t(HD);
        std::atomic<bool> attn_failed{false};
        pool_->parallel_for_checked(tasks, [&](int tid, int begin, int end) {
            int *keys = keys_.data() + size_t(tid) * keys_thread_stride_;
            float *sc_base = scores_.data() + size_t(tid) * scores_thread_stride_;
            float *sc[4] = {sc_base, sc_base + T, sc_base + 2 * T, sc_base + 3 * T};
            alignas(64) float group_out[512];
            for (int task = begin; task < end; ++task) {
                const int s = task / NKV;
                const int kh = task % NKV;
                const int m0 = s * kernels::kPackM;
                const int rows = std::min(kernels::kPackM, m_q - m0);
                uint32_t *ap_strip = ap_h_.data() + size_t(s) * strip_stride;
                const float *k_head = k_pack_.data() + size_t(kh) * kv_head_stride;
                const float *v_head = v_pack_.data() + size_t(kh) * kv_head_stride;
                const int h_base = kh * 4;

                for (int r = 0; r < rows; ++r) {
                    const int i = m0 + r;
                    const int t = pos_map ? pos_map[i] : i;
                    int nk = 0;
                    for (int kv = 0; kv < T; ++kv) {
                        if (attention_allows(ltype, size_t(t), size_t(kv), size_t(state_len),
                                             question.data(), cfg_.sliding_window))
                            keys[nk++] = kv;
                    }
                    if (nk == 0) {
                        attn_failed.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    const float *base_i = q_base + size_t(i) * size_t(q_stride);
                    const float *q0 = base_i + size_t(h_base + 0) * HD;
                    const float *q1 = base_i + size_t(h_base + 1) * HD;
                    const float *q2 = base_i + size_t(h_base + 2) * HD;
                    const float *q3 = base_i + size_t(h_base + 3) * HD;
                    const float *g_row = base_i + g_off + h_base;

                    float max_s[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                    for (int j = 0; j < nk; ++j) {
                        const float *kk = k_head + size_t(keys[j]) * HD;
                        float d[4];
                        dot4_hd128(q0, q1, q2, q3, kk, d);
                        for (int g = 0; g < 4; ++g) {
                            float v = d[g] * scale;
                            sc[g][j] = v;
                            if (v > max_s[g]) max_s[g] = v;
                        }
                    }

                    bool bad = false;
                    for (int g = 0; g < 4; ++g) {
                        __m512 sumv = _mm512_setzero_ps();
                        __m512 vmax = _mm512_set1_ps(max_s[g]);
                        int j = 0;
                        for (; j + 16 <= nk; j += 16) {
                            __m512 e = exp512(_mm512_sub_ps(_mm512_loadu_ps(sc[g] + j), vmax));
                            _mm512_storeu_ps(sc[g] + j, e);
                            sumv = _mm512_add_ps(sumv, e);
                        }
                        float sum = _mm512_reduce_add_ps(sumv);
                        for (; j < nk; ++j) {
                            sc[g][j] = std::exp(sc[g][j] - max_s[g]);
                            sum += sc[g][j];
                        }
                        if (!(sum > 0.0f) || !std::isfinite(sum)) {
                            bad = true;
                            break;
                        }
                        float inv_s = 1.0f / sum;
                        __m512 vinv = _mm512_set1_ps(inv_s * g_row[g]);
                        j = 0;
                        for (; j + 16 <= nk; j += 16)
                            _mm512_storeu_ps(sc[g] + j,
                                             _mm512_mul_ps(_mm512_loadu_ps(sc[g] + j), vinv));
                        for (; j < nk; ++j) sc[g][j] *= (inv_s * g_row[g]);
                    }
                    if (bad) {
                        attn_failed.store(true, std::memory_order_relaxed);
                        continue;
                    }

                    // Accumulate all 4 Q heads in two 64-element halves (24/32 ZMMs, 4x less V traffic).
                    for (int half = 0; half < 2; ++half) {
                        const int off = half * 64;
                        __m512 o00 = _mm512_setzero_ps(), o01 = _mm512_setzero_ps(),
                               o02 = _mm512_setzero_ps(), o03 = _mm512_setzero_ps();
                        __m512 o10 = _mm512_setzero_ps(), o11 = _mm512_setzero_ps(),
                               o12 = _mm512_setzero_ps(), o13 = _mm512_setzero_ps();
                        __m512 o20 = _mm512_setzero_ps(), o21 = _mm512_setzero_ps(),
                               o22 = _mm512_setzero_ps(), o23 = _mm512_setzero_ps();
                        __m512 o30 = _mm512_setzero_ps(), o31 = _mm512_setzero_ps(),
                               o32 = _mm512_setzero_ps(), o33 = _mm512_setzero_ps();
                        for (int j = 0; j < nk; ++j) {
                            const float *vv = v_head + size_t(keys[j]) * HD + off;
                            __m512 v0 = _mm512_loadu_ps(vv + 0);
                            __m512 v1 = _mm512_loadu_ps(vv + 16);
                            __m512 v2 = _mm512_loadu_ps(vv + 32);
                            __m512 v3 = _mm512_loadu_ps(vv + 48);
                            __m512 p0 = _mm512_set1_ps(sc[0][j]);
                            __m512 p1 = _mm512_set1_ps(sc[1][j]);
                            __m512 p2 = _mm512_set1_ps(sc[2][j]);
                            __m512 p3 = _mm512_set1_ps(sc[3][j]);
                            o00 = _mm512_fmadd_ps(p0, v0, o00); o01 = _mm512_fmadd_ps(p0, v1, o01);
                            o02 = _mm512_fmadd_ps(p0, v2, o02); o03 = _mm512_fmadd_ps(p0, v3, o03);
                            o10 = _mm512_fmadd_ps(p1, v0, o10); o11 = _mm512_fmadd_ps(p1, v1, o11);
                            o12 = _mm512_fmadd_ps(p1, v2, o12); o13 = _mm512_fmadd_ps(p1, v3, o13);
                            o20 = _mm512_fmadd_ps(p2, v0, o20); o21 = _mm512_fmadd_ps(p2, v1, o21);
                            o22 = _mm512_fmadd_ps(p2, v2, o22); o23 = _mm512_fmadd_ps(p2, v3, o23);
                            o30 = _mm512_fmadd_ps(p3, v0, o30); o31 = _mm512_fmadd_ps(p3, v1, o31);
                            o32 = _mm512_fmadd_ps(p3, v2, o32); o33 = _mm512_fmadd_ps(p3, v3, o33);
                        }
                        _mm512_store_ps(group_out + 0 * 128 + off + 0, o00);
                        _mm512_store_ps(group_out + 0 * 128 + off + 16, o01);
                        _mm512_store_ps(group_out + 0 * 128 + off + 32, o02);
                        _mm512_store_ps(group_out + 0 * 128 + off + 48, o03);
                        _mm512_store_ps(group_out + 1 * 128 + off + 0, o10);
                        _mm512_store_ps(group_out + 1 * 128 + off + 16, o11);
                        _mm512_store_ps(group_out + 1 * 128 + off + 32, o12);
                        _mm512_store_ps(group_out + 1 * 128 + off + 48, o13);
                        _mm512_store_ps(group_out + 2 * 128 + off + 0, o20);
                        _mm512_store_ps(group_out + 2 * 128 + off + 16, o21);
                        _mm512_store_ps(group_out + 2 * 128 + off + 32, o22);
                        _mm512_store_ps(group_out + 2 * 128 + off + 48, o23);
                        _mm512_store_ps(group_out + 3 * 128 + off + 0, o30);
                        _mm512_store_ps(group_out + 3 * 128 + off + 16, o31);
                        _mm512_store_ps(group_out + 3 * 128 + off + 32, o32);
                        _mm512_store_ps(group_out + 3 * 128 + off + 48, o33);
                    }
                    pack_f32_slice_to_ap(group_out, ap_strip, kh * 256, r, 512);
                }
                zero_ap_slice_tail_rows(ap_strip, kh * 256, rows, 512);
            }
        });
        return !attn_failed.load();
    };

    // Exact receptive-field pruning for the last two layers (Layer 22 Full + Layer 23 Conv):
    // Layer 23 FFN/conv_out depend ONLY on answer_slots (S_out); Layer 23 conv_in and
    // Layer 22 Q/Gate/Attn/O/FFN depend ONLY on the causal lag-7 union S_22.
    const bool prune_tail =
        cfg_.layers >= 2 && layers_[size_t(cfg_.layers - 1)].type == LayerType::Conv &&
        layers_[size_t(cfg_.layers - 2)].type == LayerType::Full;
    const int full_layers_end = prune_tail ? (cfg_.layers - 2) : cfg_.layers;

    if (full_layers_end > 0) {
        rmsnorm_to_ap_strip(live_h, layers_[0].op_norm, ap_h_.data(), live, H);
    }

    for (int li = 0; li < full_layers_end; ++li) {
        const Layer &l = layers_[size_t(li)];
        if (!check_deadline(deadline, err)) return HM_ARMOR_ERR_TIMEOUT;
        const uint16_t *next_op =
            (li + 1 < cfg_.layers) ? layers_[size_t(li + 1)].op_norm : nullptr;

        if (l.type == LayerType::Conv) {
            const int offset = li < 2 ? first : 0;
            const int count = li < 2 ? live : T;
            gemm(ap_h_.data(), l.conv_in, p1_.data(), count);
            if (li < 2) {
                if (req_slot)
                    std::copy_n(req_slot->conv_tail[li].data(), size_t(history) * H,
                                p2_.data() + size_t(first - history) * H);
                else if (reuse)
                    std::copy_n(cache.conv_history[li].data(), size_t(history) * H,
                                p2_.data() + size_t(prefix - history) * H);
            }
            pool_->parallel_for_checked(count, [&](int /*tid*/, int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    const float *b = p1_.data() + size_t(t) * size_t(3 * H);
                    const float *x = b + 2 * H;
                    float *hv = p2_.data() + size_t(offset + t) * size_t(H);
                    for (int ch = 0; ch < H; ch += 16)
                        _mm512_storeu_ps(hv + ch,
                                         _mm512_mul_ps(_mm512_loadu_ps(b + ch),
                                                       _mm512_loadu_ps(x + ch)));
                }
            });
            if (li < 2 && save_slot)
                std::copy_n(p2_.data() + size_t(save_end - history) * H, size_t(history) * H,
                            save_slot->conv_tail[li].data());
            if (li < 2 && matches && !reuse && first <= prefix)
                std::copy_n(p2_.data() + size_t(prefix - history) * H, size_t(history) * H,
                            cache.conv_history[li].data());
            const int strips = (count + kernels::kPackM - 1) / kernels::kPackM;
            const size_t strip_stride = kernels::packed_a_strip_stride_u32(H);
            pool_->parallel_for_checked(strips, [&](int /*tid*/, int begin, int end) {
                alignas(64) float row_buf[2048];
                for (int s = begin; s < end; ++s) {
                    const int m0 = s * kernels::kPackM;
                    const int rows = std::min(kernels::kPackM, count - m0);
                    uint32_t *ap_strip = ap_h_.data() + size_t(s) * strip_stride;
                    for (int r = 0; r < rows; ++r) {
                        const int t = m0 + r;
                        const float *c_ptr = p1_.data() + size_t(t) * size_t(3 * H) + H;
                        for (int ch0 = 0; ch0 < H; ch0 += 16) {
                            __m512 acc = _mm512_setzero_ps();
                            for (int j = 0; j < lag_count; ++j) {
                                int src = offset + t - history + j;
                                if (src < 0) continue;
                                acc = _mm512_fmadd_ps(
                                    _mm512_loadu_ps(l.conv_w_f32.data() + size_t(j) * size_t(H) +
                                                    ch0),
                                    _mm512_loadu_ps(p2_.data() + size_t(src) * size_t(H) + ch0),
                                    acc);
                            }
                            _mm512_store_ps(row_buf + ch0,
                                            _mm512_mul_ps(acc, _mm512_loadu_ps(c_ptr + ch0)));
                        }
                        pack_f32_row_to_ap(row_buf, ap_strip, r, H);
                    }
                    zero_ap_tail_rows(ap_strip, rows, H);
                }
            });
            gemm(ap_h_.data(), l.conv_out, hn_.data(), count);
            run_post_op_and_ffn(l, h_.data() + size_t(offset) * H, hn_.data(), count, next_op);
        } else {
            const int qkvg_stride = H + 2 * KV + NH;
            const size_t kv_head_stride = size_t(T) * size_t(HD);
            if (li == 2 && matches) {
                gemm(ap_h_.data(), l.qkvg, qkvg_.data() + size_t(first) * qkvg_stride, live);
                if (req_slot) {
                    std::copy_n(req_slot->hidden.data(), size_t(first) * H, h_.data());
                    std::copy_n(req_slot->qkvg.data(), size_t(first) * qkvg_stride, qkvg_.data());
                }
                // Cache pre-RoPE Q/K/V and gate. Positions change with the length of the request.
                auto transfer = [&](float *rows, float *saved, size_t stride) {
                    const size_t front = size_t(prefix) * stride;
                    const size_t back = size_t(T - suffix) * stride;
                    if (reuse) {
                        std::copy_n(saved, front, rows);
                        std::copy_n(saved + front, size_t(suffix) * stride, rows + back);
                    } else {
                        std::copy_n(rows, front, saved);
                        std::copy_n(rows + back, size_t(suffix) * stride, saved + front);
                    }
                };
                transfer(h_.data(), cache.hidden.data(), H);
                transfer(qkvg_.data(), cache.qkvg.data(), qkvg_stride);
            } else {
                gemm(ap_h_.data(), l.qkvg, qkvg_.data(), T);
                if (li == 2 && req_slot) {
                    std::copy_n(req_slot->hidden.data(), size_t(first) * H, h_.data());
                    std::copy_n(req_slot->qkvg.data(), size_t(first) * qkvg_stride, qkvg_.data());
                }
            }
            if (li == 2 && save_slot) {
                std::copy_n(h_.data(), size_t(save_end) * H, save_slot->hidden.data());
                std::copy_n(qkvg_.data(), size_t(save_end) * qkvg_stride, save_slot->qkvg.data());
            }
            const bool full = l.type == LayerType::Full;
            pool_->parallel_for_checked(T, [&](int /*tid*/, int begin, int end) {
                alignas(64) float tmp[256];
                for (int t = begin; t < end; ++t) {
                    float *base = qkvg_.data() + size_t(t) * size_t(qkvg_stride);
                    float *q_row = base;
                    float *k_row = base + H;
                    const float *v_row = base + H + KV;
                    float *g_row = base + H + 2 * KV;
                    for (int h = 0; h < NH; ++h) {
                        float *qh = q_row + size_t(h) * HD;
                        rmsnorm(qh, l.q_norm, tmp, HD);
                        std::memcpy(qh, tmp, size_t(HD) * sizeof(float));
                        rope(qh, t, full);
                    }
                    for (int kh = 0; kh < NKV; ++kh) {
                        float *kd = k_pack_.data() + size_t(kh) * kv_head_stride + size_t(t) * HD;
                        rmsnorm(k_row + size_t(kh) * HD, l.k_norm, kd, HD);
                        rope(kd, t, full);
                        std::memcpy(v_pack_.data() + size_t(kh) * kv_head_stride + size_t(t) * HD,
                                    v_row + size_t(kh) * HD, size_t(HD) * sizeof(float));
                    }
                    for (int h = 0; h < NH; ++h) g_row[h] = sigmoid(g_row[h]);
                }
            });
            if (!run_gqa4_to_ap(l.type, T, nullptr, qkvg_.data(), qkvg_stride, H + 2 * KV)) {
                err = "attention mask/softmax produced invalid state";
                return HM_ARMOR_ERR_NUMERIC;
            }
            gemm(ap_h_.data(), l.o_proj, hn_.data(), T);
            run_post_op_and_ffn(l, h_.data(), hn_.data(), T, next_op);
        }
    }

    auto &slot_to_out = slot_to_out_;
    if (prune_tail) {
        // Build sorted unique S_out (answer slots) and S_22 (causal width-7 receptive field).
        auto &s_out = s_out_;
        s_out.clear();
        for (size_t s : answer_slots) s_out.push_back(int(s));
        std::sort(s_out.begin(), s_out.end());
        s_out.erase(std::unique(s_out.begin(), s_out.end()), s_out.end());
        const int M_out = int(s_out.size());
        slot_to_out.resize(answer_slots.size());
        for (size_t i = 0; i < answer_slots.size(); ++i) {
            auto it = std::lower_bound(s_out.begin(), s_out.end(), int(answer_slots[i]));
            slot_to_out[i] = int(it - s_out.begin());
        }

        auto &pos_to_s22 = pos_to_s22_;
        pos_to_s22.assign(size_t(T), -1);
        auto &s_22 = s_22_;
        s_22.clear();
        for (int s : s_out) {
            int lo = std::max(0, s - (lag_count - 1));
            for (int p = lo; p <= s; ++p) {
                if (pos_to_s22[size_t(p)] < 0) {
                    pos_to_s22[size_t(p)] = 0;
                    s_22.push_back(p);
                }
            }
        }
        std::sort(s_22.begin(), s_22.end());
        const int M_22 = int(s_22.size());
        for (int i = 0; i < M_22; ++i) pos_to_s22[size_t(s_22[size_t(i)])] = i;

        // --- Layer 22 (Full Attention): K/V over all T (ap_h_ already pre-packed by Layer 21),
        //     Q/Gate/Attn/O/FFN over S_22 only ---
        {
            const Layer &l = layers_[size_t(cfg_.layers - 2)];
            if (!check_deadline(deadline, err)) return HM_ARMOR_ERR_TIMEOUT;

            const size_t kv_head_stride = size_t(T) * size_t(HD);
            if (full_layers_end == 0) {
                rmsnorm_to_ap_strip(h_.data(), l.op_norm, ap_h_.data(), T, H);
            }
            gemm(ap_h_.data(), l.kv, kv_buf_.data(), T);
            pool_->parallel_for_checked(T, [&](int /*tid*/, int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    const int sub = pos_to_s22[size_t(t)];
                    if (sub >= 0)
                        std::memcpy(h_sub_.data() + size_t(sub) * H, h_.data() + size_t(t) * H,
                                    size_t(H) * sizeof(float));
                    const float *k_row = kv_buf_.data() + size_t(t) * size_t(2 * KV);
                    const float *v_row = k_row + KV;
                    for (int kh = 0; kh < NKV; ++kh) {
                        float *kd = k_pack_.data() + size_t(kh) * kv_head_stride + size_t(t) * HD;
                        rmsnorm(k_row + size_t(kh) * HD, l.k_norm, kd, HD);
                        rope(kd, t, true);
                        std::memcpy(v_pack_.data() + size_t(kh) * kv_head_stride + size_t(t) * HD,
                                    v_row + size_t(kh) * HD, size_t(HD) * sizeof(float));
                    }
                }
            });

            rmsnorm_to_ap_strip(h_sub_.data(), l.op_norm, ap_h_.data(), M_22, H);
            gemm(ap_h_.data(), l.qg, qg_buf_.data(), M_22);

            const int qg_stride = H + NH;
            pool_->parallel_for_checked(M_22, [&](int /*tid*/, int begin, int end) {
                for (int i = begin; i < end; ++i) {
                    alignas(64) float tmp[256];
                    const int pos = s_22[size_t(i)];
                    float *q_row = qg_buf_.data() + size_t(i) * size_t(qg_stride);
                    float *g_row = q_row + H;
                    for (int h = 0; h < NH; ++h) {
                        float *qh = q_row + size_t(h) * HD;
                        rmsnorm(qh, l.q_norm, tmp, HD);
                        std::memcpy(qh, tmp, size_t(HD) * sizeof(float));
                        rope(qh, pos, true);
                    }
                    for (int h = 0; h < NH; ++h) g_row[h] = sigmoid(g_row[h]);
                }
            });

            if (!run_gqa4_to_ap(LayerType::Full, M_22, s_22.data(), qg_buf_.data(), qg_stride, H)) {
                err = "attention mask/softmax produced invalid state";
                return HM_ARMOR_ERR_NUMERIC;
            }
            gemm(ap_h_.data(), l.o_proj, hn_.data(), M_22);
            run_post_op_and_ffn(l, h_sub_.data(), hn_.data(), M_22,
                                layers_[size_t(cfg_.layers - 1)].op_norm);
        }

        // --- Layer 23 (Conv): conv_in over S_22 (ap_h_ pre-packed by Layer 22), conv_out & FFN over S_out only ---
        {
            const Layer &l = layers_[size_t(cfg_.layers - 1)];
            if (!check_deadline(deadline, err)) return HM_ARMOR_ERR_TIMEOUT;

            gemm(ap_h_.data(), l.conv_in, p1_.data(), M_22);
            // Split channels, even for one answer. Each task owns whole packed
            // K pairs and accumulates every lag in the original order.
            constexpr int block = 128;
            const int blocks = (H + block - 1) / block;
            const int strips = (M_out + kernels::kPackM - 1) / kernels::kPackM;
            const size_t strip_stride = kernels::packed_a_strip_stride_u32(H);
            pool_->parallel_for_checked(strips * blocks, [&](int /*tid*/, int begin, int end) {
                alignas(64) float row_buf[block];
                for (int task = begin; task < end; ++task) {
                    const int s = task / blocks;
                    const int ch = (task % blocks) * block;
                    const int width = std::min(block, H - ch);
                    const int m0 = s * kernels::kPackM;
                    const int rows = std::min(kernels::kPackM, M_out - m0);
                    uint32_t *ap_strip = ap_h_.data() + size_t(s) * strip_stride;
                    for (int r = 0; r < rows; ++r) {
                        const int si = m0 + r;
                        const int pos = s_out[size_t(si)];
                        const int self = pos_to_s22[size_t(pos)];
                        std::memcpy(h_out_.data() + size_t(si) * H + ch,
                                    h_sub_.data() + size_t(self) * H + ch, width * sizeof(float));
                        const float *c = p1_.data() + size_t(self) * (3 * H) + H + ch;
                        for (int k = 0; k < width; k += 16) {
                            __m512 acc = _mm512_setzero_ps();
                            for (int j = 0; j < lag_count; ++j) {
                                const int src = pos - history + j;
                                if (src < 0) continue;
                                const int idx = pos_to_s22[size_t(src)];
                                const float *b = p1_.data() + size_t(idx) * (3 * H) + ch + k;
                                __m512 bx = _mm512_mul_ps(_mm512_loadu_ps(b),
                                                         _mm512_loadu_ps(b + 2 * H));
                                const float *w = l.conv_w_f32.data() + size_t(j) * H + ch + k;
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(w), bx, acc);
                            }
                            _mm512_store_ps(row_buf + k, _mm512_mul_ps(acc, _mm512_loadu_ps(c + k)));
                        }
                        pack_f32_slice_to_ap(row_buf, ap_strip, ch / 2, r, width);
                    }
                    zero_ap_slice_tail_rows(ap_strip, ch / 2, rows, width);
                }
            });
            gemm(ap_h_.data(), l.conv_out, hn_.data(), M_out);
            run_post_op_and_ffn(l, h_out_.data(), hn_.data(), M_out);
        }
    }

    if (!check_deadline(deadline, err)) return HM_ARMOR_ERR_TIMEOUT;

    // Final embedding norm + tied output head, only at answer slots and option rows.
    out.assign(answer_slots.size() * option_ids.size(), 0.0f);
    for (size_t si = 0; si < answer_slots.size(); ++si) {
        const float *src_h =
            prune_tail ? (h_out_.data() + size_t(slot_to_out[si]) * size_t(H))
                       : (h_.data() + answer_slots[si] * size_t(H));
        rmsnorm(src_h, embed_norm_, hn_.data(), H);
        const float *hidden = hn_.data();
        for (size_t oi = 0; oi < option_ids.size(); ++oi) {
            const uint16_t *row = embed_ + size_t(option_ids[oi]) * size_t(H);
            float dot = 0.0f;
            for (int i = 0; i < H; ++i) dot += hidden[i] * kernels::bf16_to_f32(row[i]);
            if (!std::isfinite(dot)) {
                err = "non-finite answer logit";
                return HM_ARMOR_ERR_NUMERIC;
            }
            out[si * option_ids.size() + oi] = dot;
        }
    }
    if (matches && !reuse) cache.cached_rows = prefix + suffix;
    if (save_slot) {
        save_slot->tokens.assign(ids.begin(), ids.begin() + save_end);
        save_slot->valid = true;
        save_slot->last_use = ++cache.request_tick;
    }
    if (req_slot) {
        req_slot->last_use = ++cache.request_tick;
        ++cache.request_hits;
    }
    return HM_ARMOR_OK;
} catch (const pool::DispatchError &e) {
    err = e.what();
    return HM_ARMOR_ERR_MODEL;
}

} // namespace hm::d1
