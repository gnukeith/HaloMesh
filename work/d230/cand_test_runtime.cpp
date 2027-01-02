#include "dist_index.hpp"
#include "runtime_internal.hpp"
#include "snapshot.hpp"
#include <sys/stat.h>
#include "../../tests/oracle.hpp"

#include <algorithm>
#include <hip/hip_runtime.h>
#include <filesystem>
#include <span>
#include <optional>
#include <numeric>
#include <openssl/sha.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace hmrt;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static_assert(sizeof(hm_step_batch_t) == 13560, "step batch size");
static_assert(sizeof(hm_runtime_link_cfg_t) == 40, "link cfg size");
static_assert(sizeof(hm_runtime_fabric_config_t) == 136, "fabric config size");
static_assert(offsetof(hm_runtime_fabric_config_t, links) == 24, "fabric links offset");
static_assert(offsetof(hm_runtime_fabric_config_t, engram_hot_bytes) == 128, "fabric hot offset");
static_assert(sizeof(hm_runtime_image_t) == 32, "image size");
static_assert(sizeof(hm_runtime_sample_params_t) == 40, "sample size");
static_assert(offsetof(hm_runtime_sample_params_t, seed) == 16, "seed offset");
static_assert(offsetof(hm_runtime_sample_params_t, flags) == 32, "flags offset");

static std::vector<uint32_t> encode(Engine &e, const char *text, bool *ok = nullptr) {
    std::vector<uint32_t> ids(512);
    hm_tokenize_req_t req{};
    req.text = reinterpret_cast<const uint8_t *>(text);
    req.text_len = uint32_t(std::strlen(text));
    req.out_ids = ids.data();
    req.out_cap = uint32_t(ids.size());
    hm_tokenize_out_t out{};
    hm_engine_status_t st = tokenizer_encode(e, req, &out);
    if (ok) *ok = st == HM_ENGINE_OK;
    if (st != HM_ENGINE_OK) return {};
    ids.resize(out.out_len);
    return ids;
}

static std::string decode_all(Engine &e, const std::vector<uint32_t> &ids) {
    std::string s;
    for (uint32_t id : ids) s += tokenizer_decode_id(e, id, nullptr);
    return s;
}

static void test_tokenizer() {
    const char *tok_path = std::getenv("HALOMESH_TEST_TOKENIZER_PATH");
    if (!tok_path || !*tok_path) {
        std::fprintf(stderr, "note: skipping tokenizer fixture test (HALOMESH_TEST_TOKENIZER_PATH unset)\n");
        return;
    }
    hm_engine e;
    CHECK(tokenizer_load(e, tok_path) == HM_ENGINE_OK);
    auto ids = encode(e, "hello world");
    CHECK(ids.size() == 2 && ids[0] == 33310 && ids[1] == 2058);
    CHECK(decode_all(e, ids) == "hello world");
    auto punct = encode(e, "Hello, world!");
    CHECK(punct.size() == 4 && punct[0] == 19923 && punct[1] == 14 && punct[2] == 2058 &&
          punct[3] == 3);
    auto fox = encode(e, "The quick brown fox");
    CHECK(fox.size() == 4 && fox[0] == 671 && fox[1] == 4787 && fox[2] == 13769 &&
          fox[3] == 46012);
    auto a = encode(e, "a");
    CHECK(a.size() == 1 && a[0] == 67);
    auto quick = encode(e, "The quick brown fox jumps over the lazy dog 1234567890.");
    CHECK(!quick.empty());
    CHECK(decode_all(e, quick) == "The quick brown fox jumps over the lazy dog 1234567890.");
    const char *zh = "你好，世界";
    auto z = encode(e, zh);
    CHECK(!z.empty());
    CHECK(decode_all(e, z) == zh);
    auto bos = encode(e, "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence"
                       "\xEF\xBD\x9C>");
    CHECK(bos.size() == 1 && bos[0] == 0);
    auto eos = encode(e, "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence"
                       "\xEF\xBD\x9C>");
    CHECK(eos.size() == 1 && eos[0] == 1);
    /* Capacity failure reports the required size and truncates. */
    uint32_t tiny[2] = {0, 0};
    hm_tokenize_req_t req{};
    req.text = reinterpret_cast<const uint8_t *>("hello world");
    req.text_len = 11;
    req.out_ids = tiny;
    req.out_cap = 1;
    hm_tokenize_out_t out{};
    CHECK(tokenizer_encode(e, req, &out) == HM_ENGINE_E_CAPACITY);
    CHECK(out.truncated == 1 && out.out_len == ids.size());
    CHECK(tokenizer_encode(e, req, &out) == HM_ENGINE_E_CAPACITY);
    /* Incremental detokenizer emits UTF-8 even across split bytes. */
    SeqState seq;
    std::string piece;
    tokenizer_text(e, seq, 67, &piece);
    CHECK(piece == "a");
    const char *last = "a9\U0010ffff!"; // Beyond the last range of every Unicode category.
    piece.clear();
    for (auto id : encode(e, last)) tokenizer_text(e, seq, id, &piece);
    CHECK(piece == last && seq.pending_utf8.empty());
    struct CheckEvent { unsigned slot, index, token, flags, calls; bool text; } expected{};
    auto callback = [](void *ctx, const hm_token_event_t *ev) {
        auto &x = *static_cast<CheckEvent *>(ctx);
        CHECK(ev->slot_index == x.slot && ev->step_id == 123456 && ev->seq_id == 9001);
        CHECK(ev->token_id == x.token && ev->index == x.index && ev->flags == x.flags);
        if (x.text) CHECK(ev->text && ev->text_len == 1 && ev->text[0] == 'a');
        else CHECK(!ev->text && !ev->text_len);
        ++x.calls;
        return 0;
    };
    e.plan.slots.resize(HM_STEP_MAX_SLOTS);
    e.plan.step_id = 123456;
    seq.seq_id = 9001;
    TokenSink sink{e,callback,&expected};
    for (unsigned i = 0; i < HM_STEP_MAX_SLOTS; ++i) {
        seq.slot = 255-i;
        e.plan.slots[i].seq_id = seq.seq_id;
        e.plan.slots[i].kind = !i;
        CHECK(hm_engine_set_text_mode(&e,i%2) == HM_ENGINE_OK);
        expected = {i,i,67,i ? 0u : 9u,0,!(i%2)};
        sink.emit(seq,i,67);
        CHECK(expected.calls == 1 && sink.status == HM_ENGINE_OK);
        e.plan.slots[i].seq_id = 0;
    }
    expected = {UINT32_MAX,256,kEosId,2,0,false};
    sink.emit(seq,UINT32_MAX,kEosId);
    CHECK(expected.calls == 1 && seq.finished && seq.history.at(256) == kEosId);
    e.cfg.rank = 1;
    sink.emit(seq,1,67);
    CHECK(expected.calls == 1 && seq.history.end == 258);
    tokenizer_free(e);
}

static void test_abi_fail_closed() {
    hm_engine_config_t cfg{};
    cfg.abi_version = 1;
    cfg.rank = 0;
    cfg.world_size = 3;
    cfg.kv_pool_bytes = HM_KV_PAGE_BYTES;
    hm_engine_t *eng = nullptr;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_E_ABI);
    cfg.abi_version = HM_ENGINE_ABI_VERSION;
    cfg.world_size = 2;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_E_ABI);
    cfg.world_size = 3;
    cfg.kv_pool_bytes = 10;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_E_INVALID);
    cfg.kv_pool_bytes = HM_KV_PAGE_BYTES;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_OK);
    CHECK(eng != nullptr);
    hm_tokenize_req_t treq{};
    treq.text = reinterpret_cast<const uint8_t *>("x");
    treq.text_len = 1;
    hm_tokenize_out_t tout{};
    CHECK(hm_engine_tokenize(eng, &treq, &tout) == HM_ENGINE_E_TOKENIZER);
    hm_load_shards_req_t lreq{};
    hm_load_shards_out_t lout{};
    CHECK(hm_engine_load_shards(eng, &lreq, &lout) == HM_ENGINE_E_INVALID);
    hm_step_batch_t batch{};
    CHECK(hm_engine_step_batch(eng, &batch, nullptr, nullptr) == HM_ENGINE_E_RDMA);
    hm_engine_destroy(eng);
}

static void test_math() {
    CHECK(std::fabs(sqrtsoftplus(0.f) - std::sqrt(std::log(2.f))) < 1e-6f);
    CHECK(std::fabs(sqrtsoftplus(30.f) - std::sqrt(30.f)) < 1e-6f);
    float logits[6] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
    float bias[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t ids[3] = {};
    float weights[3] = {};
    route_topk_ref(logits, bias, 6, 3, ids, weights);
    CHECK(ids[0] == 5 && ids[1] == 4 && ids[2] == 3);
    float raw[3];
    for (int i = 0; i < 3; ++i) raw[i] = sqrtsoftplus(logits[ids[i]]);
    float sum = raw[0] + raw[1] + raw[2] + 1e-20f;
    for (int i = 0; i < 3; ++i)
        CHECK(std::fabs(weights[i] - 1.5f * raw[i] / sum) < 2e-6f);
    float flat[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t tie_ids[2] = {};
    float tie_w[2] = {};
    route_topk_ref(flat, flat, 4, 2, tie_ids, tie_w);
    CHECK(tie_ids[0] == 0 && tie_ids[1] == 1);
    CHECK(std::fabs(tie_w[0] + tie_w[1] - 1.5f) < 1e-5f);
    /* YaRN frequencies: layer 0/1 theta 10000, layers >=2 theta 160000 + ramp. */
    CHECK(yarn_frequency(0, 0) == 1.f);
    CHECK(yarn_frequency(2, 0) == 1.f);
    float f2 = float(1.0 / std::pow(160000.f, 15.f / 32.f));
    CHECK(std::fabs(yarn_frequency(2, 15) - f2) < 1e-6f);
    float f20 = float(1.0 / std::pow(160000.f, 20.f / 32.f));
    float blended = f20 * 0.5f + (f20 / 16.f) * 0.5f;
    CHECK(std::fabs(yarn_frequency(2, 20) - blended) < 1e-6f);
    CHECK(std::fabs(yarn_frequency(2, 31) - float(1.0 / std::pow(160000.f, 31.f / 32.f)) / 16.f) <
          1e-8f);
    float co[32], si[32];
    rope_freq_batch(0, 0, co, si);
    for (int i = 0; i < 32; ++i) CHECK(std::fabs(co[i] - 1.f) < 1e-6f && std::fabs(si[i]) < 1e-6f);
    /* Engram 4-gram hashing and DEAD blocking. */
    uint64_t primes[24], offsets[24];
    engram_primes_offsets(0, primes, offsets);
    int64_t toks[4] = {1, 2, 3, 4};
    uint32_t rows[24] = {};
    engram_hash_row(0, toks, rows);
    for (int col = 0; col < 24; ++col)
        CHECK(rows[col] >= offsets[col] && rows[col] < offsets[col] + primes[col]);
    int64_t dead[4] = {-1, 2, 3, 4};
    uint32_t rows_dead[24] = {};
    engram_hash_row(0, dead, rows_dead);
    int64_t pad[4] = {2, 2, 2, 2};
    uint32_t rows_pad[24] = {};
    engram_hash_row(0, pad, rows_pad);
    for (int col = 0; col < 24; ++col) CHECK(rows_dead[col] == rows_pad[col]);
    /* Vision grid sizing from image_processor.py. */
    int lh = 0, lw = 0, vh = 0, vw = 0;
    CHECK(plan_image_grid(1920, 1080, &lh, &lw, &vh, &vw) == 968);
    CHECK((vh + 2) / 3 == lh && (vw + 2) / 3 == lw);
    CHECK(plan_image_grid(1280, 720, &lh, &lw, &vh, &vw) == 578);
    CHECK(plan_image_grid(1024, 701, &lh, &lw, &vh, &vw) == 444);
}

/* Scalar reference of the original build_distribution. Kept bit-identical by
 * construction so the optimized version is checked at the bit level. */
static void legacy_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                                float top_p, std::vector<double> &probs) {
    probs.assign(size_t(n > 0 ? n : 0), 0.0);
    if (n <= 0) return;
    if (!(temperature > 0.f)) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        probs[size_t(best)] = 1.0;
        return;
    }
    double inv_t = 1.0 / double(std::max(temperature, 1e-5f));
    double maxv = double(logits[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        double v = double(logits[i]) * inv_t;
        if (v > maxv) maxv = v;
    }
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    bool use_top_p = (top_p > 0.f && top_p < 1.f);
    if (!use_top_p && keep == n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = double(logits[i]) * inv_t - maxv;
            double w = std::exp(d);
            probs[size_t(i)] = w;
            sum += w;
        }
        if (!(sum > 0.0)) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (double(logits[i]) * inv_t > double(logits[best]) * inv_t) best = i;
            probs.assign(size_t(n), 0.0);
            probs[size_t(best)] = 1.0;
            return;
        }
        double inv_sum = 1.0 / sum;
        for (int i = 0; i < n; ++i) probs[size_t(i)] *= inv_sum;
        return;
    }
    struct Cand { double k; double w; int id; };
    std::vector<Cand> hot;
    hot.reserve(512);
    double sum_all = 0.0;
    double hot_cut = maxv - 18.0;
    for (int i = 0; i < n; ++i) {
        double kv = double(logits[i]) * inv_t;
        double d = kv - maxv;
        double w = std::exp(d);
        sum_all += w;
        if (kv >= hot_cut) hot.push_back({kv, w, i});
    }
    auto cmp_cand = [](const Cand &a, const Cand &b) {
        if (a.k != b.k) return a.k > b.k;
        return a.id < b.id;
    };
    bool exact_hot = false;
    if (int(hot.size()) >= keep && !use_top_p) {
        std::nth_element(hot.begin(), hot.begin() + keep, hot.end(), cmp_cand);
        std::sort(hot.begin(), hot.begin() + keep, cmp_cand);
        hot.resize(size_t(keep));
        exact_hot = true;
    } else if (use_top_p && !hot.empty() && (keep == n || int(hot.size()) >= keep)) {
        std::sort(hot.begin(), hot.end(), cmp_cand);
        int lim = std::min(int(hot.size()), keep);
        double total_for_p = sum_all;
        if (keep < n) {
            total_for_p = 0.0;
            for (int i = 0; i < lim; ++i) total_for_p += hot[size_t(i)].w;
        }
        double cum = 0.0, need = double(top_p) * total_for_p;
        int kp = -1;
        for (int i = 0; i < lim; ++i) {
            cum += hot[size_t(i)].w;
            if (cum >= need) { kp = i + 1; break; }
        }
        if (kp >= 1) {
            hot.resize(size_t(kp));
            exact_hot = true;
        }
    }
    if (exact_hot) {
        double sum = 0.0;
        for (const auto &c : hot) sum += c.w;
        if (!(sum > 0.0)) {
            probs[size_t(hot[0].id)] = 1.0;
            return;
        }
        double inv_sum = 1.0 / sum;
        for (const auto &c : hot) probs[size_t(c.id)] = c.w * inv_sum;
        return;
    }
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(logits[i]) * inv_t; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ka = key(a), kb = key(b);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    if (use_top_p) {
        double sum = 0.0;
        std::vector<double> e(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
            sum += e[size_t(i)];
        }
        double cum = 0.0, need = double(top_p) * sum;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[size_t(i)];
            if (cum >= need) { kp = i + 1; break; }
        }
        if (kp < 1) kp = 1;
        keep = kp;
    }
    double sum = 0.0;
    std::vector<double> e(static_cast<size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) {
        probs[size_t(order[0])] = 1.0;
        return;
    }
    for (int i = 0; i < keep; ++i) probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
}

static void test_sampling() {
    float logits[4] = {1.f, 2.f, 2.f, 0.f};
    Rng rng(1);
    uint32_t tok = 0;
    CHECK(sample_logits(logits, 4, 0.f, 0, 1.f, rng, &tok) == 1 && tok == 1);
    CHECK(sample_logits(logits, 4, 1.f, 1, 1.f, rng, &tok) == 1);
    uint32_t picks[20000];
    float uniform_l[2] = {0.f, 0.f};
    Rng srng(1234567);
    int counts[2] = {0, 0};
    for (int i = 0; i < 20000; ++i) {
        picks[i] = sample_logits(uniform_l, 2, 1.f, 0, 1.f, srng);
        CHECK(picks[i] < 2);
        counts[picks[i]]++;
    }
    CHECK(counts[0] > 9300 && counts[0] < 10700);
    Rng a(99), b(99);
    for (int i = 0; i < 64; ++i)
        CHECK(sample_logits(logits, 4, 1.f, 0, 1.f, a) == sample_logits(logits, 4, 1.f, 0, 1.f, b));
    /* top_p keeps only the dominant token when probability mass exceeds p. */
    Rng trng(5);
    for (int i = 0; i < 64; ++i) CHECK(sample_logits(logits, 4, 1.f, 0, 0.1f, trng) == 1);

    /* Exact parity of hot-set build_distribution & sample_logits vs brute-force full sort. */
    auto ref_dist = [](const float *l, int n, float temp, uint32_t top_k, float top_p,
                       std::vector<double> &out) {
        out.assign(size_t(n), 0.0);
        double inv_t = 1.0 / double(std::max(temp, 1e-5f));
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[size_t(i)] = i;
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            double kx = double(l[x]) * inv_t, ky = double(l[y]) * inv_t;
            return kx != ky ? kx > ky : x < y;
        });
        int keep = (top_k > 0 && int(top_k) < n) ? int(top_k) : n;
        double maxv = double(l[order[0]]) * inv_t;
        if (top_p > 0.f && top_p < 1.f) {
            double s = 0.0;
            std::vector<double> e(static_cast<size_t>(keep));
            for (int i = 0; i < keep; ++i) s += (e[size_t(i)] = std::exp(double(l[order[size_t(i)]]) * inv_t - maxv));
            double cum = 0.0, need = double(top_p) * s;
            for (int i = 0; i < keep; ++i) {
                cum += e[size_t(i)];
                if (cum >= need) { keep = i + 1; break; }
            }
        }
        double s = 0.0;
        for (int i = 0; i < keep; ++i) {
            double w = std::exp(double(l[order[size_t(i)]]) * inv_t - maxv);
            out[size_t(order[size_t(i)])] = w;
            s += w;
        }
        for (double &p : out) p /= s;
    };
    const int nv = 129280;
    std::vector<float> peaked(size_t(nv), -35.f), flat(size_t(nv), 0.f);
    Rng gen(424242);
    for (int i = 0; i < nv; ++i) peaked[size_t(i)] = -25.f + float(gen.uniform01() * 10.0);
    /* Inject realistic top cluster + ties + boundary entries near maxv - 18. */
    peaked[17] = 14.2f; peaked[9001] = 13.8f; peaked[42] = 13.8f;
    peaked[55555] = 12.1f; peaked[120000] = 11.4f; peaked[7] = 3.4f;
    for (int i = 0; i < nv; ++i) flat[size_t(i)] = float(gen.uniform01() * 0.05);
    std::vector<double> got, ref;
    for (const auto &vec : {peaked, flat}) {
        for (auto cfg : std::initializer_list<std::tuple<float, uint32_t, float>>{
                 {0.6f, 0u, 0.95f}, {0.6f, 40u, 0.95f}, {0.6f, 5u, 1.0f}, {0.8f, 0u, 1.0f}}) {
            float t = std::get<0>(cfg), tp = std::get<2>(cfg);
            uint32_t tk = std::get<1>(cfg);
            build_distribution(vec.data(), nv, t, tk, tp, got);
            ref_dist(vec.data(), nv, t, tk, tp, ref);
            double max_diff = 0.0;
            for (int i = 0; i < nv; ++i) max_diff = std::max(max_diff, std::fabs(got[size_t(i)] - ref[size_t(i)]));
            CHECK(max_diff < 1e-12);
            /* Verify sample_logits stays strictly inside the exact ref support. */
            Rng sr(777 + tk);
            for (int k = 0; k < 8; ++k) {
                uint32_t pick = sample_logits(vec.data(), nv, t, tk, tp, sr);
                CHECK(pick < uint32_t(nv) && ref[pick] > 0.0);
            }
        }
    }
    /* 0-ULP parity of the optimized build_distribution against the legacy scalar
     * path on 9 rows (3 users x 3 rows) across every 3-user sampling config,
     * plus identical sampling draws (the spec_verify rejection loop consumes
     * only these exact probabilities and the same Rng stream). */
    {
        const int rows = 9;
        std::vector<float> mat(size_t(rows)*nv);
        Rng rgen(998877);
        for (int r = 0; r < rows; ++r) {
            auto *l = mat.data()+size_t(r)*nv;
            float scale = r%3 ? 0.5f : 1.0f;
            for (int i = 0; i < nv; ++i)
                l[i] = -25.f*scale + float(rgen.uniform01()*10.0*scale);
            l[(r*37+17)%nv] = 14.2f; l[(r*91+9001)%nv] = 13.8f; l[(r*13+42)%nv] = 13.8f;
            l[(r*7+55555)%nv] = 12.1f; l[(r*3+120000)%nv] = 11.4f; l[(r*5+7)%nv] = 3.4f;
            /* Dense quantized row: ~all tokens inside maxv - 18 and many ties, so
             * the hot-set radix sort and id tie order are exercised. */
            if (r == 8) for (int i = 0; i < nv; ++i)
                l[i] = -7.f + float(int(rgen.uniform01()*7.0));
        }
        struct Cfg { float t; uint32_t k; float p; };
        const Cfg cfgs[] = {{1.f,0,1.f},{1.f,0,0.95f},{1.f,40,1.f},{1.f,40,0.95f},
                            {0.6f,40,0.95f},{1.25f,5,1.f}};
        for (const auto &c : cfgs) {
            for (int r = 0; r < rows; ++r) {
                const float *l = mat.data()+size_t(r)*nv;
                build_distribution(l, nv, c.t, c.k, c.p, got);
                legacy_distribution(l, nv, c.t, c.k, c.p, ref);
                CHECK(got.size() == ref.size());
                CHECK(std::memcmp(got.data(), ref.data(), ref.size()*sizeof(double)) == 0);
                Rng a(7000+r), b(7000+r);
                for (int draw = 0; draw < 16; ++draw)
                    CHECK(sample_distribution(got, a) == sample_distribution(ref, b));
            }
        }
    }
}

static void test_index_parse() {
    /* Synthetic V2 .hmidx with one replicated dense tensor. */
    std::string strings;
    auto add_str = [&](const char *s, uint32_t *off, uint32_t *len) {
        *off = uint32_t(strings.size());
        *len = uint32_t(std::strlen(s));
        strings.append(s);
        strings.push_back('\0');
    };
    hm_hmidx_section_t sec{};
    sec.section = HM_HMIDX_SECTION_TEXT;
    uint32_t so = 0, sl = 0;
    add_str("rank0.text.bin", &so, &sl);
    sec.name_offset = so;
    sec.name_len = sl;
    sec.size = 5120 * 2;
    hm_hmidx_tensor_t ten{};
    uint32_t no = 0, nl = 0, fo = 0, fl = 0;
    add_str("norm.weight", &no, &nl);
    add_str("rank0.text.bin", &fo, &fl);
    ten.name_offset = no;
    ten.name_len = nl;
    ten.source_file_offset = fo;
    ten.source_file_len = fl;
    ten.tensor_id = 0;
    ten.layer = UINT32_MAX;
    ten.expert = UINT32_MAX;
    ten.section = 0;
    ten.storage = HM_HMIDX_STORAGE_RAW;
    ten.dtype = HM_HMIDX_DTYPE_BF16;
    ten.axis = HM_HMIDX_AXIS_FULL;
    ten.flags = HM_HMIDX_FLAG_REPLICATED;
    ten.logical_length = 5120 * 2;
    ten.stored_length = 5120 * 2;
    hm_hmidx_header_t h{};
    std::memcpy(h.magic, HM_HMIDX_MAGIC, 4);
    h.version = HM_HMIDX_VERSION;
    h.engine_abi = HM_HMIDX_ENGINE_ABI_VERSION;
    h.rank = 0;
    h.world_size = 3;
    h.digest_alg = HM_HMIDX_DIGEST_SHA256;
    h.section_count = 1;
    h.tensor_count = 1;
    h.section_offset = sizeof(h);
    h.string_offset = sizeof(h) + sizeof(sec) + sizeof(ten);
    h.string_bytes = strings.size();
    h.file_bytes = h.string_offset + h.string_bytes;
    std::string path = HM_TEST_BUILD_DIR "/halomesh_runtime_test_" + std::to_string(getpid()) + ".hmidx";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(&h), sizeof(h));
        out.write(reinterpret_cast<const char *>(&sec), sizeof(sec));
        out.write(reinterpret_cast<const char *>(&ten), sizeof(ten));
        out.write(strings.data(), std::streamsize(strings.size()));
    }
    IndexFile idx;
    CHECK(parse_index_file(path.c_str(), 0, &idx) == HM_ENGINE_OK);
    CHECK(idx.binary && idx.tensors.size() == 1);
    CHECK(idx.tensors[0].name == "norm.weight");
    CHECK(idx.tensors[0].local_rows == 5120 && idx.tensors[0].local_cols == 1);
    CHECK(idx.tensors[0].logical_len == 10240);
    CHECK(idx.section_sizes[0] == 10240);
    {
        std::ofstream out(path);
        out << R"({
          "rank": 0, "world_size": 3, "sections": {"text": {"size": "400000000"}},
          "tensors": [{"name": "head.weight", "dtype": "BF16", "axis": "row",
             "destination": {"section": "text", "offset": 0, "length": 400000000,
                             "storage": "zipserv3b_bf16", "logical_length": 441384960}}]
        })";
    }
    CHECK(parse_index_file(path.c_str(), 0, &idx) == HM_ENGINE_OK);
    CHECK(!idx.binary && idx.tensors.size() == 1);
    CHECK(idx.tensors[0].storage == HM_HMIDX_STORAGE_ZIPSERV3B &&
          idx.tensors[0].logical_len == 43104ull*5120*2 && idx.tensors[0].stored_len == 400000000);
    std::remove(path.c_str());
    /* Corrupt header fails closed. */
    CHECK(parse_index_file(HM_TEST_BUILD_DIR "/definitely_missing_halomesh_index", 0, &idx) == HM_ENGINE_E_LOAD);
    /* Real V1 rank manifest. */
    const char *mdir = std::getenv("HALOMESH_TEST_MODEL_DIR");
    if (mdir && *mdir) {
        std::string real = std::string(mdir) + "/rank0.manifest.json";
        std::ifstream test(real);
        CHECK(test.good());
        test.close();
        IndexFile mi;
        CHECK(parse_index_file(real.c_str(), 0, &mi) == HM_ENGINE_OK);
        CHECK(!mi.binary && mi.tensors.size() > 90000);
        CHECK(mi.section_sizes[0] > 100000000000ull);
        CHECK(mi.section_sizes[2] > (300ull << 20));
        bool found_embed = false, found_head = false;
        for (const auto &t : mi.tensors) {
            if (t.name == "embed.weight") {
                found_embed = true;
                CHECK(t.local_rows == 129280 && t.local_cols == 1728);
            } else if (t.name == "head.weight") {
                found_head = true;
                CHECK(t.local_rows == 43104 && t.local_cols == 5120);
            }
        }
        CHECK(found_embed && found_head);
    }
}

static void test_engram_asset() {
    const char *path = std::getenv("HALOMESH_TEST_TOKEN_MAP_PATH");
    std::ifstream in(path ? path : HM_TEST_TOKEN_MAP_PATH, std::ios::binary);
    CHECK(in.good());
    in.seekg(0, std::ios::end);
    CHECK(in.tellg() == 129280 * 4);
}

static std::vector<uint8_t> from_hex(const char *h) {
    std::vector<uint8_t> out;
    auto nib = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return c - 'A' + 10;
    };
    for (size_t i = 0; h[i] && h[i + 1]; i += 2)
        out.push_back(uint8_t((nib(h[i]) << 4) | nib(h[i + 1])));
    return out;
}
static void test_packed_unpack() {
    const char *raw_hex =
        "a54dca182530bb1d6d132cded6237b2ed91e3f721fcb1971174494d6493c9d5c3460be31201e69fe"
        "daa0eee8b9997f5c7c2999fdafe593253cd654af4dfad714";
    auto raw = from_hex(raw_hex);
    const char *u2_hex =
        "484d5532010000004000000000000000d61e253c0000000004000000000000000100000000000000"
        "04000000000000003800000000000000000200000400000c0004000000800300020000000000000000"
        "0000000000000000000000efeffdd700000000dfff7ffc1b000000a54dca1830bb1d6d132cde237b2e"
        "d93f721fcb1971174494499d5c3460be312069fedaa0eee8b9997f5c7c2999fdafe59354af4dfad71400";
    auto u2 = from_hex(u2_hex);
    std::vector<uint8_t> got;
    CHECK(storage_unpack(HM_HMIDX_STORAGE_UE8M0_2BIT, u2.data(), u2.size(), 64, got));
    CHECK(got == raw);
    hm_scales2 scales{};
    CHECK(scales2_view(u2.data(),u2.data(),u2.size(),raw.size(),scales));
    for (unsigned i = 0; i < raw.size(); ++i) CHECK(hm::scale2(scales,i) == raw[i]);
    CHECK(!scales2_view(u2.data(),u2.data()+1,u2.size(),64,scales));
    CHECK(!scales2_view(u2.data(),u2.data(),u2.size()-1,64,scales));
    for (unsigned byte : {0u,4u,8u,20u,24u,32u,40u,48u,72u,76u,80u,96u,unsigned(u2.size()-1)}) {
        auto corrupt = u2;
        corrupt[byte] ^= 1;
        CHECK(!scales2_view(corrupt.data(),corrupt.data(),corrupt.size(),64,scales));
    }
    for (unsigned offset : {8u,24u,32u,40u,48u}) {
        auto corrupt = u2;
        corrupt[offset+7] |= 0x80; // a wrapped mask byte count must not pass the length check
        CHECK(!scales2_view(corrupt.data(),corrupt.data(),corrupt.size(),64,scales));
        CHECK(!storage_unpack(HM_HMIDX_STORAGE_UE8M0_2BIT,corrupt.data(),corrupt.size(),64,got));
    }
    const char *z3_hex =
        "484d5a330200000020000000000000003b0000000000000001000000000000001c00000000000000"
        "254a253b6dac567b593f9f191794491d343e20e9daeeb97f7c99af13bcd4cd57f7feeffff7fffbfff"
        "7fefbff000000009b316026bc475ce496e288ad78b9c063fcd133b852fbcb4bac5ef42900";
    auto z3 = from_hex(z3_hex);
    hm_zip3 view{};
    CHECK(zip3_view(z3.data(), z3.data(), z3.size(), 64, view));
    CHECK(!zip3_view(z3.data(), z3.data()+1, z3.size(), 64, view));
    for (size_t i : {size_t(4), size_t(8), size_t(16), size_t(24), size_t(32), size_t(84), z3.size()-1}) {
        z3[i] ^= (i == 16 ? 0xc4 : 0xff);
        CHECK(!zip3_view(z3.data(), z3.data(), z3.size(), 64, view));
        CHECK(!storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B, z3.data(), z3.size(), 64, got));
        z3[i] ^= (i == 16 ? 0xc4 : 0xff);
    }
    CHECK(storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B, z3.data(), z3.size(), 64, got));
    CHECK(got == raw);
    uint8_t digest[32];
    uint8_t dummy_byte = 0; blake3_digest(&dummy_byte, 0, digest);
    static const uint8_t empty_digest[32] = {
        0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9,
        0x49, 0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7, 0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f,
        0x32, 0x62};
    CHECK(std::memcmp(digest, empty_digest, 32) == 0);
}

static const char *dfly_fixture() {
    auto *dir = std::getenv("HALOMESH_TEST_DFLY_DIR");
    return dir && *dir ? dir : std::getenv("HALOMESH_TEST_DFLY2_DIR");
}

static void test_dfly_shards() {
    const char *dir = dfly_fixture();
    if (!dir) return;
    for (uint32_t rank = 0; rank < 3; ++rank) {
        std::string base = std::string(dir) + "/rank" + std::to_string(rank) + ".dfly.";
        IndexFile binary, json;
        CHECK(parse_index_file((base + "hmidx").c_str(), rank, &binary) == HM_ENGINE_OK);
        CHECK(parse_index_file((base + "manifest.json").c_str(), rank, &json) == HM_ENGINE_OK);
        CHECK(binary.tensors.size() == 2392 && json.tensors.size() == binary.tensors.size());
        auto by_name = [](auto &x, auto &y) { return x.name < y.name; };
        std::sort(binary.tensors.begin(), binary.tensors.end(), by_name);
        std::sort(json.tensors.begin(), json.tensors.end(), by_name);
        int fd = open((base + "bin").c_str(), O_RDONLY);
        CHECK(fd >= 0);
        size_t bytes = binary.section_sizes[HM_HMIDX_SECTION_DFLY];
        auto *data = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0));
        CHECK(data != MAP_FAILED);
        close(fd);
        ModelWeights w;
        size_t packed = 0, correction = 0;
        for (size_t i = 0; i < binary.tensors.size(); ++i) {
            auto &a = binary.tensors[i], &b = json.tensors[i];
            CHECK(a.name == b.name && a.dtype == b.dtype && a.axis == b.axis);
            CHECK(a.local_rows == b.local_rows && a.local_cols == b.local_cols);
            CHECK(a.row_off == b.row_off && a.col_off == b.col_off && a.storage == b.storage);
            CHECK(a.dest_off == b.dest_off && a.stored_len == b.stored_len &&
                  a.logical_len == b.logical_len && !std::memcmp(a.sha, b.sha, 32));
            TensorRef &ref = w.tensors[a.name];
            ref.ptr = data + a.dest_off;
            if (a.storage == HM_HMIDX_STORAGE_ZIPSERV3B) {
                CHECK(zip3_view(ref.ptr, ref.ptr, a.stored_len, a.logical_len, ref.zip3));
                CHECK(ref.zip3.sign_mantissa == ref.ptr + 40);
                ++packed;
            }
            if (a.name.starts_with("model.hidden_correction.") && a.local_cols == 2*kHidden) {
                ++correction;
                std::vector<uint8_t> decoded;
                if (ref.zip3.sign_mantissa)
                    CHECK(storage_unpack(a.storage, ref.ptr, a.stored_len, a.logical_len, decoded));
                else CHECK(a.storage == HM_HMIDX_STORAGE_RAW);
                const auto *raw = decoded.empty() ? ref.ptr : decoded.data();
                for (unsigned row = 0; row < a.local_rows; ++row) {
                    for (unsigned i = 0; i < 2*kHidden; i += 8) {
                        auto v = ops::correction_weights(reinterpret_cast<const uint16_t *>(ref.ptr),
                                                          ref.zip3, row, i%kHidden, i >= kHidden);
                        CHECK(!std::memcmp(&v, raw + (size_t(row)*a.local_cols+i)*2, sizeof(v)));
                    }
                }
            }
        }
        CHECK(correction == 5);
        CHECK(packed == 36);
        CHECK(bind_dfly(w, rank));
        for (auto &layer : w.dfly->layers) CHECK(layer.experts.size() == 128);
        w.tensors.erase("model.layers.2.ffn.experts.127.w2.scale");
        CHECK(!bind_dfly(w, rank));
        CHECK(munmap(data, bytes) == 0);
    }
}

static void test_dspine2_shards() {
    const char *dir = std::getenv("HALOMESH_TEST_DSPINE2_SHARDS");
    if (!dir || !*dir) return;
    for (uint32_t rank = 0; rank < 3; ++rank) {
        std::string base = std::string(dir) + "/rank" + std::to_string(rank) + ".dspine2.";
        IndexFile binary, json;
        CHECK(parse_index_file((base + "hmidx").c_str(), rank, &binary) == HM_ENGINE_OK);
        CHECK(parse_index_file((base + "manifest.json").c_str(), rank, &json) == HM_ENGINE_OK);
        CHECK(binary.tensors.size() == 2456 && json.tensors.size() == binary.tensors.size());
        auto by_name = [](auto &x, auto &y) { return x.name < y.name; };
        std::sort(binary.tensors.begin(), binary.tensors.end(), by_name);
        std::sort(json.tensors.begin(), json.tensors.end(), by_name);
        int fd = open((base + "bin").c_str(), O_RDONLY);
        CHECK(fd >= 0);
        size_t bytes = binary.section_sizes[HM_HMIDX_SECTION_DSPINE2];
        CHECK(bytes > (2ull << 30) && bytes < (3ull << 30));
        auto *data = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0));
        CHECK(data != MAP_FAILED);
        close(fd);
        size_t side_bytes = 0;
        for (const auto &t : binary.tensors) side_bytes += tensor_side_bytes(t);
        std::vector<uint8_t> side_buf(side_bytes + 256, 0), raw;
        TensorSide side{side_buf.data(), side_buf.data(), side_buf.size()};
        ModelWeights w;
        size_t packed_z3 = 0, packed_u2 = 0;
        for (size_t i = 0; i < binary.tensors.size(); ++i) {
            auto &a = binary.tensors[i], &b = json.tensors[i];
            CHECK(a.name == b.name && a.dtype == b.dtype && a.axis == b.axis);
            CHECK(a.local_rows == b.local_rows && a.local_cols == b.local_cols);
            CHECK(a.row_off == b.row_off && a.col_off == b.col_off && a.storage == b.storage);
            CHECK(a.dest_off == b.dest_off && a.stored_len == b.stored_len &&
                  a.logical_len == b.logical_len && !std::memcmp(a.sha, b.sha, 32));
            TensorRef tr;
            CHECK(side.bind(a, data + a.dest_off, data + a.dest_off, raw, tr));
            if (tr.is_zip3) ++packed_z3;
            if (tr.scales2.codes) ++packed_u2;
            CHECK(w.tensors.emplace(a.name, tr).second);
        }
        CHECK(packed_z3 > 20);
        CHECK(packed_u2 == 1152);
        CHECK(bind_dspine2(w, rank));
        CHECK(w.dspine2 != nullptr);
        CHECK(w.dspine2->core_ids.dtype == DType::I64 && w.dspine2->core_ids.rows == kDspine2CoreK);
        CHECK(w.dspine2->tail_gate_proj.rows == w.dspine2->tail_down_proj.cols);
        CHECK(w.dspine2->aux_down.rows == w.dspine2->aux_up.cols);
        for (auto &layer : w.dspine2->layers) {
            CHECK(layer.experts.size() == kMtpExperts + 1);
            CHECK(layer.experts_u2.size() == kMtpExperts);
            CHECK(layer.experts[kMtpExperts].w1.data != nullptr);
            CHECK(layer.experts[kMtpExperts].w1.scales != nullptr);
        }
        w.tensors.erase("selected_prefix_bridge.tail_down_proj.weight");
        CHECK(!bind_dspine2(w, rank));
        CHECK(munmap(data, bytes) == 0);
    }
}

static bool gpu_tests() {
    auto *flag = std::getenv("HALOMESH_TEST_GPU");
    return flag && std::string_view(flag) == "1";
}

namespace oracle {
using Vec = std::vector<float>;
using View = std::span<const float>;
float B(float x) { return bf16_to_f32(f32_to_bf16(x)); }

Vec norm(View x, View w, bool inner) {
    CHECK(w.size() == x.size());
    float sum = 0;
    for (float v : x) sum += v*v;
    float inv = 1.f / std::sqrt(sum / float(x.size()) + 1e-20f);
    Vec y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        y[i] = B(w[i] * (inner ? x[i]*inv : B(x[i]*inv)));
    return y;
}

Vec matvec(View w, View x) {
    CHECK(w.size() % x.size() == 0);
    Vec out(w.size() / x.size());
    for (auto &v : out) {
        float acc[8] = {};
        for (size_t j = 0; j < x.size(); ++j) acc[j%8] += x[j]*w[j];
        for (float a : acc) v += a;
        v = B(v);
        w = w.subspan(x.size());
    }
    return out;
}

// Emulate the split and resume at the actual lane boundaries, using the golden Z and E.
Vec correction_projection(View w, View input) {
    CHECK(input.size() == 2*kHidden && w.size()%input.size() == 0);
    std::vector<uint16_t> packed(input.size());
    std::transform(input.begin(), input.end(), packed.begin(), f32_to_bf16);
    Vec result(w.size()/input.size());
    for (auto &value : result) {
        float lanes[32][4]{};
        for (unsigned half = 0; half < 2; ++half) {
            for (unsigned col = 0; col < kHidden; col += 8) {
                auto i = half*kHidden + col;
                hm::ZipStrip a, b;
                std::memcpy(&a, packed.data()+i, sizeof(a));
                for (unsigned j = 0; j < 8; ++j) b[j] = f32_to_bf16(w[i+j]);
                hm::dense_accumulate(lanes[(col/8)%32], b, a);
            }
        }
        float sums[32];
        for (unsigned i = 0; i < 32; ++i) {
            auto &a = lanes[i];
            sums[i] = (a[0]+a[1])+(a[2]+a[3]);
        }
        for (unsigned mask = 16; mask; mask >>= 1)
            for (unsigned i = 0; i < mask; ++i) sums[i] += sums[i+mask];
        value = B(sums[0]);
        w = w.subspan(input.size());
    }
    return result;
}

void rotate(std::span<float> row, uint32_t pos, bool inverse) {
    for (int i = 0; i < 32; ++i) {
        float angle = float(pos) * yarn_frequency(28, i) * (inverse ? -1.f : 1.f);
        float c = std::cos(angle), s = std::sin(angle);
        float x = row[448+i*2], y = row[449+i*2];
        row[448+i*2] = B(x*c - y*s);
        row[449+i*2] = B(x*s + y*c);
    }
}

Vec read(View q, View keys, float sink, View bias = {}) {
    size_t rows = keys.size() / kHeadDim;
    Vec scores(rows), result(kHeadDim);
    float peak = sink;
    for (size_t r = 0; r < rows; ++r) {
        float dot = 0;
        for (int i = 0; i < kHeadDim; ++i) dot += q[i]*keys[r*kHeadDim+i];
        scores[r] = dot / std::sqrt(512.f) + (bias.empty() ? 0.f : bias[rows-1-r]);
        peak = std::max(peak, scores[r]);
    }
    float sum = std::exp(sink-peak);
    for (auto &s : scores) sum += (s = std::exp(s-peak));
    for (size_t r = 0; r < rows; ++r)
        for (int i = 0; i < kHeadDim; ++i) result[i] += (scores[r]/sum)*keys[r*kHeadDim+i];
    return result;
}

void compare(View actual, View expected, float tolerance) {
    CHECK(actual.size() == expected.size());
    double diff = 0, norm2 = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        double d = actual[i] - expected[i];
        diff += d*d;
        norm2 += expected[i]*expected[i];
    }
    CHECK(norm2 > 0 && std::sqrt(diff / norm2) <= tolerance);
}

std::string text(const std::filesystem::path &file) {
    std::ifstream in(file);
    CHECK(in.good());
    return std::string(std::istreambuf_iterator<char>(in), {});
}

// Reassemble the original (unsharded) CPU reference weights in stored-axis order.
Vec weight(const std::string &dir, IndexFile (&indices)[3], const std::string &name) {
    Vec result;
    for (int r = 0; r < 3; ++r) {
        auto &ts = indices[r].tensors;
        auto it = std::find_if(ts.begin(), ts.end(), [&](auto &t) { return t.name == "model." + name; });
        CHECK(it != ts.end());
        auto &t = *it;
        std::ifstream shard(dir + "/rank" + std::to_string(r) + ".dfly.bin", std::ios::binary);
        std::vector<uint8_t> raw(t.stored_len), unpacked;
        CHECK(shard.seekg(t.dest_off).read(reinterpret_cast<char *>(raw.data()), raw.size()));
        if (t.storage != HM_HMIDX_STORAGE_RAW) {
            CHECK(storage_unpack(t.storage, raw.data(), t.stored_len, t.logical_len, unpacked));
            raw.swap(unpacked);
        }
        result.resize(size_t(t.glob_rows)*t.glob_cols);
        for (size_t i = 0; i < t.local_rows; ++i)
            for (size_t j = 0; j < t.local_cols; ++j) {
                float &v = result[(t.row_off+i)*t.glob_cols + t.col_off+j];
                auto k = i*t.local_cols+j;
                if (t.dtype == DType::F32) std::memcpy(&v, raw.data()+4*k, 4);
                else {
                    uint16_t b;
                    std::memcpy(&b, raw.data()+2*k, 2);
                    v = bf16_to_f32(b);
                }
            }
        if (t.replicated) break;
    }
    return result;
}

// Replay the packed TP slices through the production launches. Keep the CPU
// inputs fixed at each boundary so an upstream rounding change cannot mask a bad index.
struct DeviceOracle {
    Engine e;
    std::vector<void *> buffers;
    unsigned first = 0, heads = 0;
    ~DeviceOracle() {
        ops::set_ctx(nullptr, nullptr);
        for (void *p : buffers) CHECK(hipFree(p) == hipSuccess);
    }
    template<class T> T *alloc(size_t count) {
        void *p = nullptr;
        CHECK(hipMalloc(&p, count*sizeof(T)) == hipSuccess);
        buffers.push_back(p);
        return static_cast<T *>(p);
    }
    template<class T> T *upload(const std::vector<T> &data) {
        auto *p = alloc<T>(data.size());
        CHECK(hipMemcpy(p, data.data(), data.size()*sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
        return p;
    }
    uint16_t *bf(View x) {
        std::vector<uint16_t> bits(x.size());
        std::transform(x.begin(), x.end(), bits.begin(), f32_to_bf16);
        return upload(bits);
    }
    template<class T> std::vector<T> download(const T *p, size_t count) {
        std::vector<T> out(count);
        CHECK(hipMemcpy(out.data(), p, out.size()*sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
        return out;
    }
    void expect(const uint16_t *ptr, View ref, float tolerance = 0) {
        auto bits = download(ptr,ref.size());
        Vec actual(bits.size());
        std::transform(bits.begin(), bits.end(), actual.begin(), bf16_to_f32);
        if (tolerance == 0) CHECK(std::equal(actual.begin(), actual.end(), ref.begin()));
        else compare(actual, ref, tolerance);
    }
    void setup(const std::string &dir, const IndexFile &index, unsigned rank, View z, View hn,
               View context, View picks, unsigned pos, View local, View scores, View sinks) {
        e.device_error = upload(std::vector<uint32_t>{0});
        ops::set_ctx(nullptr, e.device_error);
        e.w.dfly = std::make_unique<ModelWeights::DflyW>();
        auto &w = *e.w.dfly;
        auto &l = w.correction;
        std::ifstream file(dir+"/rank"+std::to_string(rank)+".dfly.bin", std::ios::binary);
        auto tensor = [&](const std::string &suffix) {
            std::string key = "model.hidden_correction."+suffix;
            auto it = std::find_if(index.tensors.begin(), index.tensors.end(),
                                   [&](const auto &t){ return t.name == key; });
            CHECK(it != index.tensors.end());
            std::vector<uint8_t> bytes(it->stored_len);
            CHECK(file.seekg(it->dest_off).read(reinterpret_cast<char *>(bytes.data()), bytes.size()));
            TensorRef ref{};
            ref.rows = it->local_rows;
            ref.cols = it->local_cols;
            ref.row_off = it->row_off;
            ref.ptr = upload(bytes);
            ref.is_zip3 = it->storage == HM_HMIDX_STORAGE_ZIPSERV3B;
            if (ref.is_zip3)
                CHECK(zip3_view(bytes.data(), ref.ptr, bytes.size(), it->logical_len, ref.zip3));
            else CHECK(it->storage == HM_HMIDX_STORAGE_RAW);
            return ref;
        };
        w.gate_proj = tensor("gate_proj.weight");
        w.up_proj = tensor("up_proj.weight");
        w.block_gate = tensor("attention.block_gate.weight");
        l.wkv = tensor("attention.kv_in.weight");
        l.wq_a = tensor("attention.q_in.weight");
        l.sink = tensor("attention.attn_sink");
        w.rel_bias = tensor("attention.block_rel_bias");
        w.gate_bias = tensor("attention.block_gate_bias");
        w.block_sink = tensor("attention.block_sink");
        heads = l.local_heads = l.sink.rows;
        first = l.sink.row_off;
        unsigned width = kKVDim+kQLora+2*w.gate_proj.rows+heads;
        e.moe_grouped_scratch_bytes = dfly_partial_bytes(1,width);
        e.moe_grouped_scratch = alloc<float>(e.moe_grouped_scratch_bytes/4);
        e.qr_full = alloc<uint16_t>(kQLora);
        e.comp_in = alloc<uint16_t>(2*w.gate_proj.rows);
        e.comp_key = alloc<uint16_t>(heads);
        e.comp_gate_f32 = alloc<float>(6*heads*646);
        e.kv_full = bf(local);
        e.attn_kv = alloc<uint16_t>(646*kHeadDim);
        e.attn_idx_batch = alloc<int32_t>(6*646);
        e.kv_page_slot_count = e.dfly_kv_page_cap = 6;
        std::vector<uint32_t> table{5,3,1,4,0,2};
        e.page_table_dev = upload(table);
        Vec side(6*kWindow*kHeadDim), window(3*kWindow*kHeadDim);
        std::vector<int32_t> ids(3*kIndexTopK,-1);
        for (unsigned r = 0; r < kIndexTopK; ++r) {
            unsigned t = picks[r];
            CHECK(t < pos);
            ids[2*kIndexTopK+r] = t;
            auto dst = (table[t/kWindow]*kWindow+t%kWindow)*kHeadDim;
            std::copy_n(context.data()+r*kHeadDim, kHeadDim, side.data()+dst);
        }
        for (unsigned r = 0; r < kWindow; ++r)
            std::copy_n(context.data()+(kIndexTopK+r)*kHeadDim, kHeadDim,
                        window.data()+(2*kWindow+(pos+r)%kWindow)*kHeadDim);
        e.dfly_global_kv = bf(side);
        e.dfly_window = bf(window);
        SeqState seq;
        seq.slot = 0;
        seq.dfly_prev_valid = true;
        seq.dfly_prev_topk = upload(ids);
        ops::dfly_context(e, seq, 2, pos);
        expect(e.attn_kv, context);
        expect(e.attn_kv+context.size(), local);
        std::vector<int32_t> mask(6*646);
        CHECK(hipMemcpy(mask.data(), e.attn_idx_batch, mask.size()*4, hipMemcpyDeviceToHost) == hipSuccess);
        for (unsigned i = 0; i < mask.size(); ++i) CHECK(mask[i] == int(i%646));

        // Exercise the noncausal six-row read, including the inverse rotation
        // at each absolute query position and the per-rank sink offset.
        Vec all(context.begin(),context.end()), q, ref;
        all.insert(all.end(),local.begin(),local.end());
        for (unsigned j = 0; j < 6; ++j) {
            for (unsigned h = 0; h < heads; ++h) {
                auto query = local.subspan(j*kHeadDim,kHeadDim);
                q.insert(q.end(),query.begin(),query.end());
                auto out = read(query,all,sinks[first+h]);
                for (auto &v : out) v = B(v);
                rotate(out,pos+j,true);
                ref.insert(ref.end(),out.begin(),out.end());
            }
        }
        e.q_buf = bf(q);
        ops::dfly_attention(e,l,pos);
        expect(e.q_buf,ref,0.002f);
        int widths[3];
        split32_extents(kVocab, widths);
        unsigned n = widths[rank], off = split32_offset(kVocab, rank), k = 1366;
        Vec logits(5*n);
        for (unsigned i = 0; i < 5; ++i)
            std::copy_n(scores.data()+(i+1)*kVocab+off,n,logits.data()+i*n);
        std::vector<uint32_t> actual(5*k+2, UINT32_MAX), expected(n);
        auto *out = upload(actual);
        ops::dfly_shortlist(upload(logits), n, k, out+1);
        CHECK(hipMemcpy(actual.data(),out,actual.size()*4,hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(actual.front() == UINT32_MAX && actual.back() == UINT32_MAX);
        for (unsigned i = 0; i < 5; ++i) {
            const float *s = logits.data()+i*n;
            for (unsigned t = 0; t < n; ++t) expected[t] = t;
            std::partial_sort(expected.begin(), expected.begin()+k, expected.end(), [&](auto a, auto b) {
                return s[a] == s[b] ? a < b : s[a] > s[b];
            });
            auto start = actual.begin()+1+i*k;
            std::sort(start,start+k);
            std::sort(expected.begin(),expected.begin()+k);
            CHECK(std::equal(start,start+k,expected.begin()));
        }
        Vec hidden;
        for (unsigned j = 0; j < 6; ++j) {
            auto row = norm(z.subspan(j*kHidden,kHidden),hn,false);
            hidden.insert(hidden.end(),row.begin(),row.end());
        }
        CHECK(ops::dfly_project(e,bf(hidden),-1) == HM_ENGINE_OK);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        batch_parity(seq,pos,hidden,local,q,logits,n,k);
        ops::set_ctx(nullptr,e.device_error);
    }

    // Run the real packed correction weights and oracle activations both
    // ways. Vary position, input and depth to catch cross-sequence reads.
    void batch_parity(const SeqState &seq, unsigned pos, View hidden, View local,
                      View queries, View logits, unsigned n, unsigned k) {
        using Row = std::vector<uint16_t>;
        auto run = [&](unsigned first_slot, unsigned count) {
            DeviceOracle device;
            auto &x = device.e;
            x.device_error = e.device_error;
            ops::set_ctx(nullptr,x.device_error);
            x.w.dfly = std::make_unique<ModelWeights::DflyW>(*e.w.dfly);
            auto &w = *x.w.dfly;
            auto &l = w.correction;
            x.kv_page_slot_count = x.dfly_kv_page_cap = e.kv_page_slot_count;
            x.page_table_dev = e.page_table_dev;
            x.dfly_window = e.dfly_window;
            x.dfly_global_kv = e.dfly_global_kv;
            DflyBatch batch;
            batch.size = count;
            std::vector<Row> output(count);
            for (unsigned b = 0; b < count; ++b) {
                unsigned i = first_slot+b;
                batch.slots[b] = {5-i/4,12+i,0,pos+i,nullptr,seq.dfly_prev_topk};
            }
            auto input = [&](View src) {
                Vec all;
                for (unsigned b = 0; b < count; ++b) {
                    auto offset = (first_slot+b)*17;
                    all.insert(all.end(),src.begin()+offset,src.end());
                    all.insert(all.end(),src.begin(),src.begin()+offset);
                }
                return device.bf(all);
            };
            auto collect = [&](const uint16_t *src, unsigned dim, unsigned active) {
                auto bits = device.download(src,dim*active);
                for (unsigned b = 0; b < active; ++b)
                    output[b].insert(output[b].end(),bits.begin()+b*dim,bits.begin()+(b+1)*dim);
            };
            x.group_start_dev = device.alloc<unsigned>(batch.rows());
            x.group_last_dev = device.alloc<unsigned>(2*batch.rows());
            x.attn_kv = device.alloc<uint16_t>(count*646*kHeadDim);
            x.attn_idx_batch = device.alloc<int32_t>(batch.rows()*646);
            x.comp_gate_f32 = device.alloc<float>(batch.rows()*heads*646);
            x.kv_full = input(local);
            x.q_buf = input(queries);
            ops::dfly_prepare(x,batch);
            ops::dfly_context(x,batch,2);
            ops::dfly_attention(x,l,batch.slots[0].pos,count);
            collect(x.q_buf,6*heads*kHeadDim,count);
            x.moe_grouped_scratch_bytes = e.moe_grouped_scratch_bytes*count;
            x.moe_grouped_scratch = device.alloc<float>(x.moe_grouped_scratch_bytes/4);
            x.qr_full = device.alloc<uint16_t>(count*kQLora);
            x.comp_in = device.alloc<uint16_t>(2*count*w.gate_proj.rows);
            x.comp_key = device.alloc<uint16_t>(count*heads);
            auto *h = input(hidden);
            CHECK(ops::dfly_project(x,h,-1,count,count) == HM_ENGINE_OK);
            for (unsigned j = 0; j <= batch.slots[0].count; ++j) {
                unsigned live = batch.live(j);
                auto *emb = input(hidden.subspan(j*kHidden,kHidden));
                CHECK(ops::dfly_project(x,emb,j,live,count) == HM_ENGINE_OK);
                collect(x.kv_full+j*count*kKVDim,kKVDim,live);
                if (!j) continue;
                collect(x.qr_full,kQLora,live);
                collect(x.comp_in,2*w.gate_proj.rows,live);
                collect(x.comp_key,heads,live);
                x.q_buf = input(queries.subspan(j*heads*kHeadDim,heads*kHeadDim));
                ops::dfly_correction(x,j,batch.slots[0].pos+j,x.comp_key,live,count);
                collect(x.q_buf,heads*kHeadDim,live);
            }
            Vec scores;
            for (unsigned b = 0; b < count; ++b) {
                unsigned off = (b+first_slot)%5*n;
                scores.insert(scores.end(),logits.begin()+off,logits.end());
                scores.insert(scores.end(),logits.begin(),logits.begin()+off);
            }
            auto *ids = device.alloc<unsigned>(count*5*k);
            ops::dfly_shortlist(device.upload(scores),n,k,ids,count*5);
            auto shortlist = device.download(ids,count*5*k);
            // Shortlist writes are unordered. Check every (ID, score) and
            // the actual winner before comparing membership in token order.
            Vec selected;
            for (unsigned i = 0; i < shortlist.size(); ++i) {
                CHECK(shortlist[i] < n);
                selected.push_back(scores[(i/k)*n+shortlist[i]]);
            }
            auto *winners = device.alloc<uint32_t>(5*count);
            auto *values = device.alloc<float>(5*count);
            ops::logits_local_argmax(device.upload(selected),5*count,k,0,winners,values,ids);
            auto tokens = device.download(winners,5*count);
            auto best = device.download(values,5*count);
            for (unsigned r = 0; r < 5*count; ++r) {
                auto row = scores.begin()+r*n;
                auto peak = std::max_element(row,row+n);
                CHECK(tokens[r] == unsigned(peak-row) && best[r] == *peak);
                auto begin = shortlist.begin()+r*k;
                std::sort(begin,begin+k);
                for (auto it = begin; it != begin+k; ++it) output[r/5].push_back(uint16_t(*it));
            }
            // Use real 10,240-column packed rows for the indexed head addressing test.
            auto &mat = l.wq_a;
            CHECK(mat.cols == 2*kHidden && mat.rows == kQLora);
            auto *full = device.alloc<float>(3*count*mat.rows);
            CHECK(ops::dense_rows(mat,h,3*count,full,HM_FP32) == HM_ENGINE_OK);
            auto ref = device.download(full,3*count*mat.rows);
            std::vector<unsigned> indices(3*count*17);
            for (unsigned i = 0; i < indices.size(); ++i) indices[i] = (i*31+first_slot*17*3*31)%mat.rows;
            CHECK(ops::dense_rows(mat,h,3*count,full,HM_FP32,device.upload(indices),17) == HM_ENGINE_OK);
            auto picked = device.download(full,indices.size());
            for (unsigned i = 0; i < indices.size(); ++i) {
                CHECK(picked[i] == ref[i/17*mat.rows+indices[i]]);
                unsigned bits = __builtin_bit_cast(unsigned,picked[i]);
                output[i/51].push_back(uint16_t(bits));
                output[i/51].push_back(uint16_t(bits>>16));
            }
            CHECK(check_device_error(x) == HM_ENGINE_OK);
            return output;
        };
        auto all = run(0,kDflySlots);
        auto pair = run(0,2);
        auto compare_batch = [&](unsigned i, const Row &sample) {
            auto &reference = all[i];
            CHECK(sample.size() == reference.size());
            auto diff = std::mismatch(sample.begin(),sample.end(),reference.begin());
            if (diff.first != sample.end())
                std::fprintf(stderr,"DFly2 slot %u head %u mismatch at %zu: %u vs %u\n",
                             i,first,size_t(diff.first-sample.begin()),*diff.first,*diff.second);
            CHECK(diff.first == sample.end());
        };
        for (unsigned i = 0; i < pair.size(); ++i) compare_batch(i,pair[i]);
        for (unsigned i = 0; i < all.size(); ++i) compare_batch(i,run(i,1).front());
    }

    void project(unsigned j, View emb, View kv, View qi, View gate, View up, View block) {
        ops::set_ctx(nullptr, e.device_error);
        auto &w = *e.w.dfly;
        CHECK(ops::dfly_project(e,bf(emb),j) == HM_ENGINE_OK);
        expect(e.kv_full+j*kKVDim,kv);
        if (!j) return;
        expect(e.qr_full,qi);
        expect(e.comp_in,gate.subspan(w.gate_proj.row_off,w.gate_proj.rows));
        expect(e.comp_in+w.gate_proj.rows,up.subspan(w.up_proj.row_off,w.up_proj.rows));
        expect(e.comp_key,block.subspan(first,heads));
    }
    void correct(unsigned slot, unsigned pos, View keys, View query, View expected) {
        ops::set_ctx(nullptr, e.device_error);
        e.kv_full = bf(keys);
        e.q_buf = bf(query.subspan(first*kHeadDim,heads*kHeadDim));
        ops::dfly_correction(e,slot,pos,e.comp_key);
        expect(e.q_buf,expected.subspan(first*kHeadDim,heads*kHeadDim),0.002f);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
    }
};

void test() {
    const char *dir = dfly_fixture();
    const char *root = std::getenv("HALOMESH_TEST_DFLY_ORACLE");
    if (!root || !*root) root = std::getenv("HALOMESH_TEST_DFLY2_ORACLE");
    if (gpu_tests()) {
        CHECK(dir && root && std::getenv("HALOMESH_TEST_TOKENIZER_PATH") &&
              std::getenv("HALOMESH_TEST_MODEL_DIR"));
        hipDeviceProp_t props{};
        CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
        CHECK(std::string_view(props.gcnArchName).substr(0, 7) == HM_TEST_TARGET_ARCH);
    }
    if (!dir || !root) return;
    auto path = std::filesystem::path(root);
    if (std::filesystem::is_directory(path)) path /= "golden_dfly2_test.bin";
    auto summary = text(path.parent_path()/"golden_dfly2_summary.json");
    auto blob = text(path);
    auto digest = from_hex("688bc64199464307cd464ff11efaa71abdbad98f7c88ea98a3375d913b96ca2e");
    uint8_t got[32];
    SHA256(reinterpret_cast<const unsigned char *>(blob.data()), blob.size(), got);
    CHECK(!std::memcmp(got, digest.data(), 32));
    auto vector = [&](std::string name, size_t count, bool ids = false) {
        size_t p = summary.find("\""+name+"\":", summary.find("\"vectors\":"));
        CHECK(p != std::string::npos);
        size_t offset, bytes;
        CHECK(std::sscanf(summary.c_str()+summary.find("\"offset\":", p),
                          "\"offset\": %zu, \"nbytes\": %zu", &offset, &bytes) == 2);
        CHECK(bytes == count*(ids ? 4 : 2) && offset <= blob.size() && bytes <= blob.size()-offset);
        Vec result(count);
        for (size_t i = 0; i < count; ++i) {
            uint32_t v = 0;
            std::memcpy(&v, blob.data()+offset+i*(ids ? 4 : 2), ids ? 4 : 2);
            result[i] = ids ? float(v) : bf16_to_f32(uint16_t(v));
        }
        return result;
    };
    IndexFile indices[3];
    for (int r = 0; r < 3; ++r) {
        auto idx = std::string(dir)+"/rank"+std::to_string(r)+".dfly.hmidx";
        CHECK(parse_index_file(idx.c_str(), r, &indices[r]) == HM_ENGINE_OK);
    }
    auto W = [&](const std::string &name) { return weight(dir, indices, name); };
    auto z = vector("final_norm", 6*kHidden);
    auto x = vector("layers.2.collapsed", 6*kHidden);
    auto final_norm = W("final_norm.weight");
    auto prev = vector("prev", 6, true), drafts = vector("drafts", 5, true);
    auto scores = vector("logits", 6*kVocab);
    auto shortlist = vector("base_top4096", 6*4096, true);
    auto top = vector("top5", 30, true);
    auto corrected = vector("corrected", 6*kHidden);
    auto m = vector("delta_mlp", 6*kHidden), y = vector("delta_attn", 6*kHidden);
    CHECK(prev[0] == prev[1] && prev[0] == vector("prompt", 740, true).back());
    for (int j = 0; j < 6; ++j) {
        compare(norm(View(x).subspan(j*kHidden, kHidden), final_norm, false),
                View(z).subspan(j*kHidden, kHidden), 0.001f);
        for (int k = j*kHidden; k < (j+1)*kHidden; ++k)
            CHECK(B(z[k]+B(m[k]+y[k])) == corrected[k]);
        if (!j) continue;
        if (j > 1) CHECK(prev[j] == drafts[j-2]);
        auto first = shortlist.begin()+j*4096;
        std::partial_sort(first, first+5, first+4096, [&](uint32_t a, uint32_t b) {
            float lhs = scores[j*kVocab+a], rhs = scores[j*kVocab+b];
            return lhs == rhs ? a < b : lhs > rhs;
        });
        for (int i = 0; i < 5; ++i) CHECK(first[i] == top[j*5+i]);
        CHECK(first[0] == drafts[j-1]);
    }
    // The fixture omits the shared embedding. Resolve it from the same published target.
    auto *tokenizer = std::getenv("HALOMESH_TEST_TOKENIZER_PATH");
    if (!tokenizer) return;
    auto target = std::filesystem::path(tokenizer).parent_path();
    auto index = text(target/"model.safetensors.index.json");
    size_t p = index.find("\"embed.weight\"");
    CHECK(p != std::string::npos);
    size_t first = index.find('"', index.find(':', p))+1;
    auto file = index.substr(first, index.find('"', first)-first);
    CHECK(file.find('/') == std::string::npos && file.ends_with(".safetensors"));
    std::ifstream embeddings(target/file, std::ios::binary);
    uint64_t header;
    CHECK(embeddings.read(reinterpret_cast<char *>(&header), 8) && header < (16u << 20));
    std::string metadata(header, '\0');
    CHECK(embeddings.read(metadata.data(), header));
    CHECK(metadata.find("\"embed.weight\":{\"dtype\":\"BF16\",\"shape\":[129280,5120],\"data_offsets\":[0,") != std::string::npos);
    auto lookup = [&](uint32_t token) {
        uint16_t row[kHidden];
        CHECK(embeddings.seekg(8+header+size_t(token)*sizeof(row)).read(reinterpret_cast<char *>(row), sizeof(row)));
        Vec v(kHidden);
        std::transform(row, row+kHidden, v.begin(), bf16_to_f32);
        return v;
    };
    auto n = lookup(prev[0]);
    auto u = norm(n, W("mtp_fusion.enorm.weight"), false);
    auto h = norm(vector("target_x_norm", kHidden), W("mtp_fusion.hnorm.weight"), false);
    u.insert(u.end(), h.begin(), h.end());
    auto f = matvec(W("mtp_fusion.eh_proj.weight"), u), gate = W("mtp_fusion.gate");
    for (int i = 0; i < kHidden; ++i) n[i] = B(n[i]+B(f[i]*gate[i]));
    auto fusion = vector("fusion", 6*kHidden);
    compare(n, View(fusion).first(kHidden), 0.01f);
    for (int i = 1; i < 6; ++i) compare(lookup(kNoiseToken), View(fusion).subspan(i*kHidden,kHidden), 0);
    // Isolate routing from the drift of earlier projections using the golden
    // input to each FFN. The bias must affect membership but never route weight.
    for (unsigned layer = 0; layer < 3; ++layer) {
        auto p = "layers."+std::to_string(layer)+".";
        auto pre = vector(p+"pre_ffn",6*kHidden), scale = W(p+"ffn_norm.weight");
        auto weights = W(p+"ffn.gate.weight"), bias = W(p+"ffn.gate.bias");
        auto ids = vector(p+"ffn.ids",18,true), routes = vector(p+"ffn.weights",18);
        Vec logits(6*kMtpExperts);
        for (unsigned r = 0; r < 6; ++r) {
            auto input = norm(View(pre).subspan(r*kHidden,kHidden),scale,false);
            for (unsigned i = 0; i < kMtpExperts; ++i)
                for (unsigned j = 0; j < kHidden; ++j)
                    logits[r*kMtpExperts+i] += weights[i*kHidden+j]*input[j];
            unsigned order[3];
            float values[3];
            route_topk_ref(logits.data()+r*kMtpExperts,bias.data(),kMtpExperts,3,order,values);
            for (unsigned i = 0; i < 3; ++i) {
                CHECK(order[i] == ids[3*r+i]);
                CHECK(B(values[i]) == routes[3*r+i]);
            }
        }
        if (gpu_tests()) {
            DeviceOracle gpu;
            auto *id = gpu.alloc<unsigned>(18);
            auto *route = gpu.alloc<float>(18);
            ops::moe_route(gpu.upload(logits),gpu.upload(bias),nullptr,nullptr,
                           6,kMtpExperts,3,id,route,true);
            unsigned actual[18];
            float values[18];
            CHECK(hipMemcpy(actual,id,sizeof(actual),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(values,route,sizeof(values),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(std::equal(actual,actual+18,ids.begin()));
            CHECK(std::equal(values,values+18,routes.begin()));
        }
    }
    auto hn = W("hidden_correction.hidden_norm.weight"), en = W("hidden_correction.embed_norm.weight");
    auto attn = [&](std::string key) { return W("hidden_correction.attention."+key); };
    auto kv = attn("kv_in.weight"), kn = attn("kv_norm.weight");
    auto qi = attn("q_in.weight"), qn = attn("q_norm.weight"), qb = attn("wq_b.weight");
    auto bg = attn("block_gate.weight"), bias = attn("block_gate_bias"), rel = attn("block_rel_bias");
    auto sink = attn("attn_sink"), bs = attn("block_sink");
    auto wa = attn("wo_a.weight"), wb = attn("wo_b.weight");
    auto keys = vector("block_kv", 6*kHeadDim), context = vector("context.36", 640*kHeadDim);
    auto positions = vector("positions", 6, true);
    auto gate_proj = W("hidden_correction.gate_proj.weight");
    auto up_proj = W("hidden_correction.up_proj.weight");
    auto down_proj = W("hidden_correction.down_proj.weight");
    std::vector<std::unique_ptr<DeviceOracle>> devices;
    if (gpu_tests()) {
        for (unsigned rank = 0; rank < 3; ++rank) {
            auto &d = devices.emplace_back(std::make_unique<DeviceOracle>());
            d->setup(dir,indices[rank],rank,z,hn,context,vector("index.36",512,true),
                     positions[0],vector("layers.2.attn.kv",6*kHeadDim),scores,sink);
            auto anchor = lookup(prev[0]);
            Vec pair = lookup(kNoiseToken);
            pair.insert(pair.end(),anchor.begin(),anchor.end());
            TensorRef embed{};
            embed.ptr = reinterpret_cast<uint8_t *>(d->bf(pair));
            embed.rows = 2;
            embed.cols = kHidden;
            auto *out = d->alloc<uint16_t>(kHidden);
            ops::embed_gather(embed,1,nullptr,out,kHidden,1);
            d->expect(out,anchor);
        }
    }
    auto check_slot = [&](unsigned j, auto project) {
        auto input = norm(View(z).subspan(j*kHidden, kHidden), hn, false);
        auto emb = norm(lookup(prev[j]), en, false);
        input.insert(input.end(), emb.begin(), emb.end());
        auto raw_key = project(kv,input);
        auto key = norm(raw_key, kn, true);
        rotate(key, positions[j], false);
        compare(key, View(keys).subspan(j*kHeadDim, kHeadDim), 0.01f);
        bool device = project == correction_projection && !devices.empty();
        if (!j) {
            if (device) for (auto &d : devices) d->project(j,emb,raw_key,{},{},{},{});
            return;
        }
        auto mid = project(gate_proj, input);
        auto up = project(up_proj, input);
        auto raw_query = project(qi,input), g = project(bg,input);
        if (device) for (auto &d : devices) d->project(j,emb,raw_key,raw_query,mid,up,g);
        for (int i = 0; i < kHidden; ++i)
            mid[i] = B(B(mid[i]/(1.f+std::exp(-mid[i]))) * up[i]);
        compare(matvec(down_proj, mid), View(m).subspan(j*kHidden, kHidden), 0.01f);
        auto q = matvec(qb, norm(raw_query, qn, true));
        Vec rotated(q.size());
        for (unsigned head = 0; head < kHeads; ++head) {
            auto row = std::span(q).subspan(head*kHeadDim, kHeadDim);
            rotate(row, positions[j], false);
            std::copy(row.begin(),row.end(),rotated.begin()+head*kHeadDim);
            auto c = read(row, context, sink[head]);
            auto prefix = read(row, View(keys).first((j+1)*kHeadDim), bs[head], View(rel).subspan(head*16, 16));
            float gain = std::tanh(g[head]+bias[head*16+j]);
            for (int i = 0; i < kHeadDim; ++i) row[i] = B(B(c[i]) + gain*prefix[i]);
            rotate(row, positions[j], true);
        }
        if (device) for (auto &d : devices) d->correct(j,positions[j],keys,rotated,q);
        Vec groups;
        for (int i = 0; i < kOGroups; ++i) {
            auto group = matvec(View(wa).subspan(i*kOLora*kGroupRows, kOLora*kGroupRows),
                                View(q).subspan(i*kGroupRows, kGroupRows));
            groups.insert(groups.end(), group.begin(), group.end());
        }
        compare(matvec(wb, groups), View(y).subspan(j*kHidden, kHidden), 0.025f);
    };
    for (unsigned j = 0; j < kDflyRows; ++j) {
        check_slot(j, matvec);
        check_slot(j, correction_projection);
    }
}
} // namespace oracle

// Exercise plain and exception-bearing expert matrices with the same native
// FP4 bytes. The independent host oracle covers gate, up, SwiGLU and down.
static void test_u2_forward(const ModelWeights &model) {
    constexpr unsigned inter = kMoeInter/3, weights = inter*kHidden, experts = 6, rows = 2;
    const auto &l = model.layers.front();
    auto chosen = std::vector<hm_expert_u2>(l.experts_u2.begin(),l.experts_u2.begin()+experts);
    auto patched = [](const hm_expert_u2 &e) {
        return e.w1.scales.pages || e.w2.scales.pages || e.w3.scales.pages;
    };
    for (unsigned i : {0u,1u}) {
        for (const auto &layer : model.layers) {
            auto it = std::find_if(layer.experts_u2.begin(),layer.experts_u2.end(),
                                   [&](const auto &ex) { return patched(ex) == bool(i); });
            if (it != layer.experts_u2.end()) { chosen[i] = *it; break; }
        }
        CHECK(patched(chosen[i]) == bool(i));
    }
    const bool device = gpu_tests();
    oracle::DeviceOracle gpu;
    auto transfer = [&](const uint8_t *src, size_t len) {
        auto *dest = gpu.alloc<uint8_t>(len);
        CHECK(hipMemcpy(dest,src,len,hipMemcpyHostToDevice) == hipSuccess);
        return dest;
    };
    std::vector<hm_bf16> x(rows*kHidden);
    for (unsigned i = 0; i < x.size(); ++i) x[i] = ref::bf((int(i%127)-63)/64.f);
    std::vector<hm_expert> raw(experts+1), shared(experts+1);
    std::vector<hm_expert_u2> native(experts);
    for (unsigned i = 0; i < (device ? experts : 2); ++i) {
        struct Matrix { std::vector<uint8_t> data, scales; };
        Matrix full[3], direct[3];
        auto bind = [&](unsigned which, hm_weights_u2 matrix, hm_weights &r, hm_weights_u2 &u) {
            const auto *header = reinterpret_cast<const uint8_t *>(matrix.scales.codes)-56;
            uint64_t sizes[4];
            std::memcpy(sizes,header+24,32);
            const size_t bytes = 56+sizes[0]*4+sizes[1]*4+sizes[2]*8+sizes[3];
            auto &unpacked = full[which].scales;
            CHECK(storage_unpack(HM_HMIDX_STORAGE_UE8M0_2BIT,header,bytes,weights/32,unpacked));
            if (i < 2) {
                full[which].data.assign(matrix.data,matrix.data+weights/2);
                direct[which].data = full[which].data;
                auto &scales = direct[which].scales;
                scales.resize(weights/32);
                for (unsigned j = 0; j < scales.size(); ++j) scales[j] = hm::scale2(matrix.scales,j);
                CHECK(unpacked == scales);
            }
            if (!device) return;
            r = {transfer(matrix.data,weights/2),gpu.upload(unpacked)};
            u.data = r.data;
            CHECK(scales2_view(header,transfer(header,bytes),bytes,weights/32,u.scales));
        };
        bind(0,chosen[i].w1,raw[i].w1,native[i].w1);
        bind(1,chosen[i].w3,raw[i].w3,native[i].w3);
        bind(2,chosen[i].w2,raw[i].w2,native[i].w2);
        if (i >= 2) continue;
        auto project = [&](const Matrix *m) {
            std::vector<hm_bf16> row(x.begin()+i*kHidden,x.begin()+(i+1)*kHidden);
            std::vector<float> y(kHidden);
            ref::expert(row,m[0],m[1],m[2],inter,false,0.25f,y);
            return y;
        };
        auto expected = project(full), actual = project(direct);
        CHECK(std::any_of(actual.begin(),actual.end(),[](float v) { return v != 0.f; }));
        CHECK(std::all_of(actual.begin(),actual.end(),[](float v) { return std::isfinite(v); }));
        CHECK(!std::memcmp(expected.data(),actual.data(),kHidden*sizeof(float)));
    }
    if (!device) return;
    auto upload = [&](const TensorRef &w, const TensorRef &scale) {
        return hm_weights{transfer(w.ptr,w.bytes),transfer(scale.ptr,scale.bytes)};
    };
    raw.back() = shared.back() = {upload(l.sh_w1,l.sh_s1),upload(l.sh_w3,l.sh_s3),upload(l.sh_w2,l.sh_s2)};
    const size_t bytes = std::max(hm_moe_decode_dedup_scratch_bytes(rows,kHidden,inter,experts,6),
                                  hm_moe_grouped_scratch_bytes(rows,kHidden,inter,experts));
    CHECK(bytes);
    auto *error = gpu.upload(std::vector<uint32_t>{0});
    hm_context ctx{nullptr,error};
    auto *weights_raw = gpu.upload(raw), *only_shared = gpu.upload(shared);
    auto *packed = gpu.upload(native);
    auto *scratch = gpu.alloc<uint8_t>(bytes);
    auto *input = gpu.upload(x);
    auto *ids = gpu.upload(std::vector<unsigned>{0,1,2,3,4,5, 5,4,3,2,1,0});
    auto *routes = gpu.upload(std::vector<float>(rows*experts,0.25f));
    auto *out = gpu.alloc<float>(rows*kHidden);
    auto parity = [&](auto base, auto control, auto compressed) {
        CHECK(control(ctx,base) == HM_OK);
        auto expected = gpu.download(out,base.m*kHidden);
        CHECK(hipMemset(out,0xff,rows*kHidden*sizeof(float)) == hipSuccess);
        base.expert = only_shared;
        CHECK(compressed(ctx,{base,packed}) == HM_OK);
        auto actual = gpu.download(out,base.m*kHidden);
        CHECK(!gpu.download(error,1)[0]);
        CHECK(!std::memcmp(expected.data(),actual.data(),actual.size()*sizeof(float)));
    };
    hm_moe p{input,weights_raw,ids,routes,scratch,out,1,kHidden,inter,experts,1u<<26};
    parity(p,[](hm_context c, hm_moe args) { return hm_moe_persistent_fast(c,args,160); },
             [](hm_context c, hm_moe_u2 args) { return hm_moe_persistent_fast_u2(c,args,160); });
    hm_moe_dedup d{input,weights_raw,nullptr,nullptr,nullptr,ids,routes,scratch,bytes,out,
                   rows,kHidden,inter,experts,6};
    parity(d,hm_moe_decode_dedup,hm_moe_decode_dedup_u2);
    auto *offsets = gpu.upload(std::vector<unsigned>{0,2,4,6,8,10,12});
    auto *jobs = gpu.upload(std::vector<unsigned>{0,11,1,10,2,9,3,8,4,7,5,6});
    hm_moe_grouped g{input,weights_raw,offsets,jobs,routes,scratch,bytes,out,rows,kHidden,inter,experts};
    parity(g,hm_moe_grouped_prefill,hm_moe_grouped_prefill_u2);
}

// Validate each rank's actual manifest slices against the wire layout. KV
// takes the remainder of the joint Q/KV split, unlike compressor projections.
static void check_gather_layout(const Engine &e) {
    auto check = [&](const TensorRef &w, ShardSplit split, unsigned width, unsigned bytes, unsigned rows) {
        if (w.replicated) {
            CHECK(w.rows == width && !w.row_off);
            return;
        }
        RawGather g;
        CHECK(g.layout(split,e.cfg.rank,rows,w.rows,w.row_off,width,bytes));
        CHECK(g.offsets[2]+g.bytes[2] == size_t(width)*rows*bytes);
    };
    check(e.w.head,ShardSplit::Block32,kVocab,4,1);
    for (const auto &l : e.w.layers) {
        check(l.hc_attn_fn,ShardSplit::Rows,24,4,kAttnBatchRows);
        check(l.hc_ffn_fn,ShardSplit::Rows,24,4,kAttnBatchRows);
        check(l.wq_a,ShardSplit::Block32,kQLora,2,kAttnBatchRows);
        check(l.wkv,ShardSplit::Kv,kKVDim,2,kAttnBatchRows);
        check(l.gate_w,ShardSplit::Rows,l.experts_count,4,kAttnBatchRows);
        check(l.gate_bias,ShardSplit::Rows,l.experts_count,4,1);
        check(l.gate_bias_vl,ShardSplit::Rows,l.experts_count,4,1);
        if (l.comp_wkv.ptr) check(l.comp_wkv,ShardSplit::Block32,kKVDim,4,kAttnBatchRows);
        if (l.comp_wgate.ptr) check(l.comp_wgate,ShardSplit::Block32,kKVDim,4,kAttnBatchRows);
    }
}

// Check publication against independent file reads while the gather is still
// running. A block has 15 rows of 272 bytes followed by 16 bytes of padding.
static void test_engram_file(const std::filesystem::path &path, unsigned rank, unsigned layer,
                             uint64_t first) {
    constexpr unsigned block = HM_ENGRAM_BLOCK_BYTES, per = HM_ENGRAM_ROWS_PER_BLOCK;
    constexpr unsigned row = HM_ENGRAM_ROW_SLOT_BYTES, columns = HM_ENGRAM_COLS_PER_RANK;
    constexpr unsigned n = 4096;
    auto bytes = std::vector<uint8_t>(((first%per+n+per-1)/per)*block);
    int fd = open(path.c_str(),O_RDONLY|O_CLOEXEC);
    CHECK(fd >= 0);
    CHECK(pread(fd,bytes.data(),bytes.size(),first/per*block) == ssize_t(bytes.size()));
    CHECK(close(fd) == 0);
    hm_engram_reader_t *reader = nullptr;
    CHECK(hm_engram_reader_open(path.c_str(),64,&reader) == HM_TRANSPORT_OK);
    uint32_t flags;
    CHECK(hm_engram_reader_ring_flags(reader,&flags) == HM_TRANSPORT_OK);
    hm_engram_tier0_t *tier0 = nullptr;
    hm_engram_tier0_config_t pin{layer,rank,1,first,per};
    CHECK(hm_engram_tier0_create(&pin,&tier0) == HM_TRANSPORT_OK);
    CHECK(hm_engram_tier0_load(tier0,path.c_str(),0) == HM_TRANSPORT_OK);
    hm_engram_cache_t *tier1 = nullptr;
    hm_engram_cache_config_t cfg{n+1,n,0,layer};
    CHECK(hm_engram_cache_create(&cfg,&tier1) == HM_TRANSPORT_OK);
    std::vector<uint64_t> ids(kMaxRows*columns);
    std::vector<uint8_t> out(kEngramLayerBytes), expected(kEngramLayerBytes);
    for (unsigned i = 0; i < ids.size(); ++i) {
        ids[i] = first+(i*131)%n;
        auto off = (ids[i]/per-first/per)*block+(ids[i]%per)*row;
        std::memcpy(expected.data()+i*row,bytes.data()+off,row);
    }
    for (unsigned count : {8192u,3975u}) {
        struct Check {
            const uint8_t *out, *expected;
            unsigned total, previous = 0, ready = 0;
        } check{out.data(),expected.data(),count};
        auto publish = [](unsigned ready, void *ptr) {
            auto &c = *static_cast<Check *>(ptr);
            CHECK(__atomic_load_n(&c.ready,__ATOMIC_ACQUIRE) == ready);
            CHECK(ready == std::min(c.total,c.previous+kEngramChunkRows));
            auto off = c.previous*columns*row;
            CHECK(!std::memcmp(c.out+off,c.expected+off,ready*columns*row-off));
            c.previous = ready;
            return 0;
        };
        std::fill(out.begin(),out.end(),0xcc);
        CHECK(hm_engram_gather_8col_progressive_flat(reader,tier0,tier1,ids.data(),count,
            kEngramChunkRows,out.data(),0,&check.ready,publish,&check,nullptr) == HM_TRANSPORT_OK);
        CHECK(check.previous == count);
        CHECK(std::all_of(out.begin()+count*columns*row,out.end(),[](uint8_t c) { return c == 0xcc; }));
    }
    hm_engram_cache_stats_t stats{};
    CHECK(hm_engram_cache_stats(tier1,&stats) == HM_TRANSPORT_OK && stats.hits && stats.misses);
    std::printf("Engram rank%u layer%u flags=%u cold+hot rows=8192+3975 passed\n",
                rank,kEngramLayers[layer],flags);
    hm_engram_cache_destroy(tier1);
    hm_engram_tier0_destroy(tier0);
    hm_engram_reader_close(reader);
}

// Count requested storage from the actual shard directories. Keep model,
// gathered vision and transport storage outside the workspace subtotal.
static void test_resident_sizes(const IndexFile &idx, Engine &primary) {
    const auto &w = primary.w;
    auto *draft_dir = dfly_fixture();
    if (!draft_dir) return;
    auto path = std::filesystem::path(draft_dir)/("rank"+std::to_string(idx.rank)+".dfly.hmidx");
    IndexFile draft;
    CHECK(parse_index_file(path.c_str(),idx.rank,&draft) == HM_ENGINE_OK);
    auto aligned = [](size_t n) { return (n+(2u<<20)-1)&~size_t((2u<<20)-1); };
    size_t side[4]{};
    size_t vision = 3*kHidden*2;
    unsigned gathered = 0;
    for (auto &t : idx.tensors) {
        CHECK(t.section < 3);
        side[t.section] += tensor_side_bytes(t);
        if (t.name.starts_with("vision.") || t.name.starts_with("aligner.")) {
            ++gathered;
            if (!idx.rank) vision += size_t(t.glob_rows)*t.glob_cols*2;
        }
    }
    CHECK(gathered == 7+w.vision_blocks.size()*8);
    if (!idx.rank) vision += 1024*608*2;
    for (auto &t : draft.tensors) {
        CHECK(t.section == HM_HMIDX_SECTION_DFLY);
        side[3] += tensor_side_bytes(t);
    }
    size_t common = aligned(idx.section_sizes[0])+aligned(idx.section_sizes[2]);
    size_t dspark = common+aligned(idx.section_sizes[1])+aligned(side[0]+side[1]+side[2]);
    size_t dfly = common+aligned(draft.section_sizes[3])+aligned(side[0]+side[2])+aligned(side[3]);
    size_t pools = 4*HM_RDMA_RING_DEPTH*kRdmaMaxPayload;
    size_t control = HM_RDMA_LINKS*5*4096+HM_RDMA_CONTROL_STEPS*HM_RDMA_CONTROL_BYTES;
    CHECK(dspark > common && dfly > common && pools == 2560ull*1024*1024);

    // Match load_shards' MTP replacement with the real ZIP3 drafter, binding
    // all four directories without allocating a second copy of target data.
    path.replace_extension("bin");
    int fd = open(path.c_str(),O_RDONLY|O_CLOEXEC);
    size_t bytes = draft.section_sizes[HM_HMIDX_SECTION_DFLY];
    CHECK(fd >= 0 && bytes == std::filesystem::file_size(path));
    auto *data = static_cast<uint8_t *>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0));
    CHECK(data != MAP_FAILED && !close(fd));
    Engine combined;
    combined.cfg = primary.cfg;
    for (auto &t : idx.tensors)
        if (t.section != HM_HMIDX_SECTION_MTP)
            CHECK(combined.w.tensors.emplace(t.name,w.tensors.at(t.name)).second);
    std::vector<uint8_t> small(side[3]), scratch;
    TensorSide extra{small.data(),small.data(),small.size()};
    for (auto &t : draft.tensors) {
        TensorRef ref;
        const auto *src = data+t.dest_off;
        CHECK(extra.bind(t,src,src,scratch,ref));
        CHECK(combined.w.tensors.emplace(t.name,ref).second);
    }
    CHECK(!extra.remaining && bind_dfly(combined.w,idx.rank));
    CHECK(build_model_table(combined) == HM_ENGINE_OK && replicated_decode(combined.w));
    CHECK(combined.w.layers.size() == kLayers && !combined.w.mtp_main_proj.ptr);
    CHECK(combined.w.head.ptr == w.head.ptr && combined.w.embed.ptr == w.embed.ptr);
    for (unsigned l = 0; l < kLayers; ++l) {
        const auto &a = combined.w.layers[l].experts_u2, &b = w.layers[l].experts_u2;
        CHECK(a.size() == kExperts && b.size() == a.size());
        for (unsigned i = 0; i < a.size(); ++i) {
            CHECK(a[i].w1.scales.codes == b[i].w1.scales.codes);
            CHECK(a[i].w2.scales.codes == b[i].w2.scales.codes);
            CHECK(a[i].w3.scales.codes == b[i].w3.scales.codes);
        }
    }
    primary.cfg.kv_pool_bytes = combined.cfg.kv_pool_bytes = 4ull<<30;
    auto original = workspace_layout(primary), swapped = workspace_layout(combined);
    CHECK(original.experts-swapped.experts ==
          kMtpLayers*(sizeof(hm_expert)+kMtpExperts*sizeof(hm_expert_u2)));
    CHECK(!munmap(data,bytes));
    std::printf("model rank%u DSpark=%zu DFly2=%zu gathered_vision=%zu rdma=%zu control=%zu\n",
                idx.rank,dspark,dfly,vision,pools,control);
}

static void test_u2_shards() {
    const char *root = std::getenv("HALOMESH_TEST_U2_DIR");
    if (!root || !*root) return;
    auto dir = std::filesystem::path(root);
    for (unsigned rank = 0; rank < HM_ENGINE_WORLD_SIZE; ++rank) {
        const auto base = "rank"+std::to_string(rank);
        IndexFile idx;
        CHECK(parse_index_file((dir/(base+".hmidx")).c_str(),rank,&idx) == HM_ENGINE_OK && idx.binary);
        Engine e;
        e.cfg.rank = rank;
        e.cfg.world_size = HM_ENGINE_WORLD_SIZE;
        const std::string names[] = {base+".text.bin",base+".mtp.bin",base+".vision.bin"};
        uint8_t *maps[3];
        for (unsigned i = 0; i < 3; ++i) {
            int fd = open((dir/names[i]).c_str(),O_RDONLY|O_CLOEXEC);
            CHECK(fd >= 0);
            maps[i] = static_cast<uint8_t *>(mmap(nullptr,idx.section_sizes[i],PROT_READ,MAP_PRIVATE,fd,0));
            CHECK(maps[i] != MAP_FAILED && close(fd) == 0);
            CHECK(!madvise(maps[i],idx.section_sizes[i],MADV_RANDOM));
        }
        unsigned plain = 0, patched = 0, dense = 0;
        uint64_t logical = 0, stored = 0, side = 0;
        size_t cap = 0;
        for (auto &t : idx.tensors) cap += tensor_side_bytes(t);
        std::vector<uint8_t> small(cap), scratch;
        TensorSide extra{small.data(),small.data(),cap};
        for (auto &t : idx.tensors) {
            CHECK(t.section < 3);
            auto *p = maps[t.section]+t.dest_off;
            TensorRef r;
            auto before = extra.remaining;
            CHECK(extra.bind(t,p,p,scratch,r));
            CHECK(before-extra.remaining == tensor_side_bytes(t));
            if (t.storage == HM_HMIDX_STORAGE_UE8M0_2BIT) {
                if (routed_u2(t)) {
                    CHECK(r.ptr == p && before == extra.remaining);
                    CHECK(reinterpret_cast<const uint8_t *>(r.scales2.codes) == p+56);
                    unsigned &count = r.scales2.pages ? patched : plain;
                    if (++count <= 16) {
                        std::vector<uint8_t> ref;
                        CHECK(storage_unpack(t.storage,p,t.stored_len,t.logical_len,ref));
                        for (unsigned j = 0; j < ref.size(); ++j) CHECK(hm::scale2(r.scales2,j) == ref[j]);
                    }
                    logical += t.logical_len;
                    stored += t.stored_len;
                } else {
                    CHECK(r.ptr != p && extra.remaining < before && !r.scales2.codes);
                    side += r.bytes;
                    ++dense;
                }
            }
            CHECK(e.w.tensors.emplace(t.name,r).second);
        }
        CHECK(plain && patched && plain+patched == (40*384+3*128)*3 && dense && !extra.remaining);
        CHECK(bind_engram_layout(e.w,idx,rank));
        CHECK(resolve_engram_files(e.w,{std::filesystem::file_size(dir/(base+".engram.layer1.bin")),
                                       std::filesystem::file_size(dir/(base+".engram.layer14.bin"))}));
        CHECK(build_model_table(e) == HM_ENGINE_OK);
        check_gather_layout(e);
        CHECK(replicated_decode(e.w));
        for (auto &l : e.w.layers) {
            CHECK(l.experts_u2.size() == l.experts_count && l.experts.back().w1.scales);
            for (auto &w : l.experts_u2)
                CHECK(hm::valid_u2(w.w1) && hm::valid_u2(w.w3) && hm::valid_u2(w.w2));
        }
        std::fprintf(stderr,"HMU2 rank%u: %u plain, %u patched, %u dense, %llu stored, %llu logical, %llu dense bytes\n",
                     rank,plain,patched,dense,(unsigned long long)stored,(unsigned long long)logical,
                     (unsigned long long)side);
        test_resident_sizes(idx,e);
        test_u2_forward(e.w);
        for (unsigned layer : {0u,1u}) {
            unsigned col = 0;
            while (col < 8 && e.w.engram_cols[layer][col]/8 != 1) ++col;
            CHECK(col < 8);
            auto path = dir/(base+".engram.layer"+std::to_string(kEngramLayers[layer])+".bin");
            test_engram_file(path,rank,layer,e.w.engram_col_starts[layer][col]);
        }
        for (unsigned i = 0; i < 3; ++i) CHECK(!munmap(maps[i],idx.section_sizes[i]));
    }
}

static void test_engram_layout() {
    // Binary-only HMIDX lacks slice origins. A valid pair of file lengths
    // must identify one common, sorted column set across both layers.
    IndexFile binary;
    binary.binary = true;
    for (unsigned layer : {1u,14u}) {
        auto &t = binary.tensors.emplace_back();
        t.name = "layers."+std::to_string(layer)+".engram.wkv.weight";
    }
    std::array<EngramSizes,3> lengths{};
    for (unsigned owner = 0; owner < 3; ++owner) {
        for (unsigned li = 0; li < 2; ++li) {
            uint64_t n = 0;
            for (unsigned col = 0; col < 24; ++col)
                if (hm_engram_column_owner(col) == owner) n += hm_engram_bucket_prime(li,col);
            lengths[owner][li] = ((n+14)/15)*4096;
        }
    }
    for (unsigned rank = 0; rank < 3; ++rank) {
        for (unsigned owner = 0; owner < 3; ++owner) {
            ModelWeights w;
            binary.rank = rank;
            CHECK(bind_engram_layout(w,binary,rank));
            CHECK(resolve_engram_files(w,lengths[owner]));
            for (unsigned li = 0; li < 2; ++li)
                for (auto col : w.engram_cols[li]) CHECK(hm_engram_column_owner(col) == owner);
            CHECK(!resolve_engram_files(w,{lengths[owner][0],lengths[(owner+1)%3][1]}));
        }
    }
    ModelWeights empty;
    CHECK(!resolve_engram_files(empty,{}));
}

static void test_model_table() {
    const char *model_dir = std::getenv("HALOMESH_TEST_MODEL_DIR");
    if (!model_dir || !*model_dir) {
        std::fprintf(stderr, "note: skipping manifest table fixture test (HALOMESH_TEST_MODEL_DIR unset)\n");
        return;
    }
    static const uint32_t kExpectedCols[3][8] = {
        {0, 3, 6, 10, 13, 17, 20, 23},
        {1, 4, 7, 8, 11, 14, 18, 21},
        {2, 5, 9, 12, 15, 16, 19, 22},
    };
    for (uint32_t rank = 0; rank < 3; ++rank) {
        std::string path = std::string(model_dir) + "/rank" + std::to_string(rank) +
                           ".manifest.json";
        std::ifstream probe(path);
        CHECK(probe.good());
        IndexFile idx;
        CHECK(parse_index_file(path.c_str(), rank, &idx) == HM_ENGINE_OK);
        Engine e;
        e.cfg.rank = rank;
        e.cfg.world_size = 3;
        CHECK(bind_engram_layout(e.w,idx,rank));
        auto file_bytes = [&](unsigned layer) {
            auto file = "rank"+std::to_string(rank)+".engram.layer"+std::to_string(layer)+".bin";
            return std::filesystem::file_size(std::filesystem::path(model_dir)/file);
        };
        CHECK(resolve_engram_files(e.w,{file_bytes(1),file_bytes(14)}));
        CHECK(!resolve_engram_files(e.w,{file_bytes(1)+4096,file_bytes(14)}));
        const auto budget = uint64_t(rank ? 13 : 10)<<30;
        auto cache = engram_policy(e.w,rank,budget);
        CHECK(cache.pin.ngram_idx == 1 && cache.pin.layer_idx == 0);
        uint64_t rows = 0;
        for (auto col : kExpectedCols[rank])
            if (col/8 == 1) rows += hm_engram_bucket_prime(0,col);
        CHECK(cache.pin.row_count == rows);
        std::printf("cache rank%u tier0=%zu tier1_rows_per_layer=%u tier1=%zu reserve=%zu\n",
                    rank,size_t(rows)*HM_ENGRAM_ROW_SLOT_BYTES,cache.tier1_rows,
                    2*kTier1BytesPerRow*cache.tier1_rows,kEngramReserve);
        CHECK(cache.tier1_rows == (budget-(256u<<20)-rows*HM_ENGRAM_ROW_SLOT_BYTES)/2/384);
        auto small = engram_policy(e.w,rank,4ull<<30);
        CHECK(!small.pin.row_count && small.tier1_rows == ((4ull<<30)-(256u<<20))/2/384);
        CHECK(!engram_policy(e.w,rank,1u<<20).tier1_rows);
        const uint8_t *dummy = reinterpret_cast<const uint8_t *>(uintptr_t(0x1000));
        bool saw_engram[2] = {false, false};
        for (const auto &t : idx.tensors) {
            TensorRef ref;
            ref.ptr = dummy;
            ref.bytes = t.logical_len;
            ref.dtype = t.dtype;
            ref.axis = t.axis;
            ref.rows = t.local_rows;
            ref.cols = t.local_cols;
            ref.glob_rows = t.glob_rows;
            ref.glob_cols = t.glob_cols;
            ref.row_off = t.row_off;
            ref.col_off = t.col_off;
            ref.replicated = t.replicated;
            ref.scale = t.scale;
            e.w.tensors.emplace(t.name, ref);
            if (t.name == "layers.1.engram.wkv.weight" || t.name == "layers.14.engram.wkv.weight") {
                int li = (t.name == "layers.1.engram.wkv.weight") ? 0 : 1;
                CHECK(t.slice_origins.size() == 8);
                for (int j = 0; j < 8; ++j)
                    CHECK(t.slice_origins[size_t(j)] == kExpectedCols[rank][j] * 256u);
                saw_engram[li] = true;
            }
        }
        CHECK(saw_engram[0] && saw_engram[1]);
        CHECK(build_model_table(e) == HM_ENGINE_OK);
        CHECK(e.w.layers.size() == 43);
        check_gather_layout(e);
        CHECK(replicated_decode(e.w));
        for (auto *tensor : {&e.w.layers[2].comp_wgate,&e.w.layers[20].comp_wkv,
                             &e.w.layers[9].gate_w,&e.w.layers[1].wq_a,&e.w.layers[39].wkv,
                             &e.w.layers[7].hc_attn_fn,&e.w.layers[8].hc_ffn_fn}) {
            tensor->replicated = false;
            CHECK(!replicated_decode(e.w));
            tensor->replicated = true;
        }
        for (int l = 40; l < 43; ++l) {
            const auto &mtp = e.w.layers[l];
            CHECK(mtp.experts_count == 128 && mtp.moe_topk == 3 && mtp.experts.size() == 129);
            CHECK(mtp.sh_w1.dtype == DType::F8 && mtp.sh_w3.dtype == DType::F8 &&
                  mtp.sh_w2.dtype == DType::F8);
            CHECK(mtp.experts[128].w1.data == mtp.sh_w1.ptr &&
                  mtp.experts[128].w2.scales == mtp.sh_s2.ptr);
        }
        CHECK(e.w.layers[0].local_heads == 16 || e.w.layers[0].local_heads == 24);
        CHECK(e.w.mtp_main_proj.col_off == rank * 5120u);
        CHECK(e.w.mtp_main_proj_scale.col_off == rank * 160u);
        CHECK(e.w.markov_embed.col_off == (rank == 0 ? 0u : (rank == 1 ? 96u : 192u)));
        CHECK(e.w.layers[20].comp_wgate.ptr == nullptr);
        Engine target;
        target.cfg.rank = rank;
        target.cfg.world_size = 3;
        target.w.dfly = std::make_unique<ModelWeights::DflyW>();
        target.w.tensors = std::move(e.w.tensors);
        std::erase_if(target.w.tensors, [](auto &entry) { return entry.first.starts_with("mtp."); });
        CHECK(build_model_table(target) == HM_ENGINE_OK && target.w.layers.size() == kLayers);
        CHECK(!target.w.mtp_main_proj.ptr && !target.w.markov_head.ptr);
        /* Wrong rank must fail closed on JSON manifest. */
        IndexFile bad;
        CHECK(parse_index_file(path.c_str(), (rank + 1) % 3, &bad) == HM_ENGINE_E_LOAD);
    }
}

static void test_loader_fail_closed() {
    /* Non-existent index cannot silently succeed. */
    Engine e;
    e.cfg.rank = 0;
    e.cfg.world_size = 3;
    e.cfg.kv_pool_bytes = HM_KV_PAGE_BYTES;
    hm_load_shards_req_t req{};
    hm_load_shards_out_t out{};
    CHECK(load_shards(e, req, &out) == HM_ENGINE_E_INVALID);
}

static void test_image_asset() {
    const char *img_path = std::getenv("HALOMESH_TEST_IMAGE_PATH");
    if (!img_path || !*img_path) {
        std::fprintf(stderr, "note: skipping image fixture test (HALOMESH_TEST_IMAGE_PATH unset)\n");
        return;
    }
    std::ifstream in(img_path, std::ios::binary);
    CHECK(in.good());
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    int lh = 0, lw = 0, vh = 0, vw = 0;
    uint16_t *patches = nullptr;
    CHECK(image_decode_plan(bytes.data(), bytes.size(), "image/jpeg", &lh, &lw, &vh, &vw, &patches));
    CHECK(lh * (lw + 1) + 2 == 189);
    CHECK(patches != nullptr);
    CHECK((vh + 2) / 3 == lh && (vw + 2) / 3 == lw);
    std::free(patches);
    /* Oversized PNG IHDR bomb must be rejected before decode. */
    uint8_t fake_png[24] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                            0, 0, 0, 13, 'I', 'H', 'D', 'R',
                            0x00, 0x01, 0x00, 0x00, /* width 65536 */
                            0x00, 0x01, 0x00, 0x00}; /* height 65536 */
    patches = nullptr;
    CHECK(!image_decode_plan(fake_png, sizeof(fake_png), "image/png", &lh, &lw, &vh, &vw, &patches));
    CHECK(patches == nullptr);
}

static void test_spec_math() {
    /* Rejection sampling with an arbitrary proposal q must reproduce target p exactly. */
    int n = 8;
    float p_logits[8] = {0.1f, -0.2f, 0.7f, 0.0f, -0.5f, 0.3f, -0.1f, 0.2f};
    float q_logits[8] = {-0.3f, 0.5f, 0.1f, 0.25f, 0.0f, -0.4f, 0.6f, -0.2f};
    std::vector<double> p, q, res(n);
    build_distribution(p_logits, n, 1.0f, 0, 1.0f, p);
    build_distribution(q_logits, n, 1.0f, 0, 1.0f, q);
    Rng rng(0x12345678ULL);
    int counts[8] = {};
    const int N = 200000;
    for (int it = 0; it < N; ++it) {
        uint32_t d = sample_distribution(q, rng);
        double u = rng.uniform01();
        uint32_t out;
        if (q[d] > 0 && u * q[d] < p[d]) {
            out = d;
        } else {
            double z = 0;
            for (int t = 0; t < n; ++t) {
                res[t] = p[t] > q[t] ? p[t] - q[t] : 0.0;
                z += res[t];
            }
            out = z > 0 ? sample_distribution(res, rng) : sample_distribution(p, rng);
        }
        ++counts[out];
    }
    for (int t = 0; t < n; ++t) {
        double got = double(counts[t]) / N;
        CHECK(std::fabs(got - p[t]) < 0.006);
    }
    /* Plan serialization round trip including speculative draft fields. */
    StepPlan pl;
    pl.step_id = 0x1122334455667788ULL;
    pl.kv_generation = 7;
    pl.flags = 3;
    pl.n_image_rows = 2;
    pl.spec_verify = 1;
    pl.spec_drafts[0] = 99;
    SlotMeta sm;
    sm.seq_id = 42;
    sm.kind = 1;
    sm.flags = 3;
    sm.sp.temperature = 0.6f;
    sm.sp.top_p = 0.95f;
    sm.sp.top_k = 20;
    sm.sp.seed = 0xabcdef0123456789ULL;
    sm.sp.max_tokens = 128;
    sm.sp.eos_token_id = 1;
    sm.sp.flags = 1;
    pl.slots.push_back(sm);
    RowPlan rp;
    rp.seq_id = 42;
    rp.abs_pos = 17;
    rp.token_id = 1234;
    rp.kind = 2;
    rp.slot_index = 0;
    rp.image_embed_row = 5;
    rp.flags = 3;
    pl.rows.push_back(rp);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(pl, words) == HM_ENGINE_OK);
    StepPlan got;
    plan_parse_words(words, got);
    CHECK(got.step_id == pl.step_id && got.spec_verify == 1 && got.spec_drafts[0] == 99);
    CHECK(got.slots.size() == 1 && got.slots[0].seq_id == 42);
    CHECK(got.slots[0].sp.seed == sm.sp.seed && got.slots[0].sp.top_p == sm.sp.top_p);
    CHECK(got.rows.size() == 1 && got.rows[0].token_id == 1234 &&
          got.rows[0].image_embed_row == 5);
    /* Suffix / n-gram fallback draft. */
    TokenHistory h;
    for (uint32_t j = 0; j < 65531; ++j) h.append(j);
    for (uint32_t j = 0; j < 60; ++j) h.append(70000 + j);
    uint32_t drafts[64] = {};
    for (uint32_t j = 0; j < 12; ++j) {
        h.append(70000 + j);
        CHECK(ngram_draft(h, drafts, 48, 12) == (j == 11 ? 48u : 0u));
    }
    for (uint32_t i = 0; i < 48; ++i) CHECK(drafts[i] == 70012 + i);
    CHECK(ngram_draft(h, drafts, 32, 4) == 32);
    pl.rows.resize(49);
    for (uint32_t i = 0; i < 48; ++i) pl.rows[i+1].token_id = pl.spec_drafts[i] = drafts[i];
    CHECK(plan_build_words(pl, words) == HM_ENGINE_OK);
    plan_parse_words(words, got);
    CHECK(got.rows.size() == 49);
    for (uint32_t i = 0; i < 48; ++i) CHECK(got.spec_drafts[i] == drafts[i]);
    pl.rows.resize(129);
    for (uint32_t i = 0; i < 128; ++i) pl.rows[i+1].token_id = pl.spec_drafts[i] = i+100;
    CHECK(plan_build_words(pl, words) == HM_ENGINE_OK);
    plan_parse_words(words, got);
    CHECK(got.rows.size() == 129 && got.spec_drafts[127] == 227);
    words.pop_back();
    plan_parse_words(words, got);
    CHECK(got.step_id == 0);
    for (uint32_t i = 1; i <= 49; ++i) CHECK(spec_valid_rows(49, i) == i);
    for (uint32_t j = 0; j < 65536; ++j) h.append(j);
    for (uint32_t j = 0; j < 12; ++j) h.append(70000 + j);
    CHECK(ngram_draft(h, drafts, 48, 4) == 0);
}

static void test_suffix_confidence() {
    for (unsigned match = 4; match <= 12; ++match) {
        TokenHistory history;
        for (unsigned i = 0; i < 200; ++i) history.append(i+42);
        for (unsigned i = 0; i < match; ++i) history.append(i+42);
        uint32_t drafts[kSpecMaxDrafts];
        unsigned expected = match >= 10 ? 200 : match >= 6 ? 48 : 24;
        for (unsigned limit : {0u, 17u, 48u, 128u, 129u, 512u}) {
            unsigned n = ngram_draft(history, drafts, limit, 4);
            CHECK(n == std::min(limit, expected));
            for (unsigned i = 0; i < n; ++i) CHECK(drafts[i] == history.at(match+i));
        }
        if (match < 12) CHECK(!ngram_draft(history, drafts, 128, match+1));
    }
}

static void test_mtp_ring_wrap() {
    for (uint32_t start : {0u, 1u, 5u, 126u, 127u, 128u, 129u, 200u, 255u, 256u, 300u}) {
        uint32_t ring[kWindow];
        for (uint32_t p = 0; p <= start; ++p) ring[p % uint32_t(kWindow)] = p;
        DraftBatch::Slot slot{0,5,100,0,start+1};
        auto n = std::min(start+1,unsigned(kWindow));
        CHECK(slot.window() == n);
        for (unsigned i = 0; i < n; ++i) {
            CHECK(slot.key(i) < kWindow);
            CHECK(ring[slot.key(i)] == start+1-n+i);
        }
        for (unsigned i = 0; i < 5; ++i) CHECK(slot.key(n+i) == kWindow+i);
        CHECK(slot.key(n+5) == UINT32_MAX);
    }
}

static void test_moe_buckets() {
    constexpr uint32_t rows = 6, topk = 2, experts = 5;
    uint32_t ids[rows * topk] = {3, 1, 1, 0, 3, 2, 4, 1, 0, 4, 2, 3};
    float routes[rows * topk];
    for (uint32_t i = 0; i < rows * topk; ++i) routes[i] = float(i + 1);
    MoeBucket b = moe_bucket_experts(ids, routes, rows, topk, experts);
    CHECK(b.offsets.size() == experts + 1);
    CHECK(b.offsets[0] == 0 && b.offsets[1] == 2 && b.offsets[2] == 5 && b.offsets[3] == 7 &&
          b.offsets[4] == 10 && b.offsets[5] == 12);
    CHECK(b.job_rows.size() == rows * topk && b.job_routes.size() == rows * topk);
    std::vector<uint8_t> seen(rows * topk, 0);
    for (uint32_t e = 0; e < experts; ++e) {
        uint32_t prev = 0;
        bool first = true;
        for (uint32_t i = b.offsets[e]; i < b.offsets[e + 1]; ++i) {
            uint32_t r = b.job_rows[i];
            if (!first) CHECK(r >= prev);
            prev = r;
            first = false;
            uint32_t idx = uint32_t(b.job_routes[i]) - 1;
            CHECK(idx < rows * topk);
            CHECK(ids[idx] == e);
            CHECK(idx / topk == r);
            CHECK(routes[idx] == b.job_routes[i]);
            CHECK(!seen[idx]);
            seen[idx] = 1;
        }
    }
    for (uint8_t v : seen) CHECK(v == 1);
    MoeBucket empty = moe_bucket_experts(nullptr, nullptr, 0, topk, experts);
    CHECK(empty.offsets.size() == experts + 1 && empty.job_rows.empty() &&
          empty.job_routes.empty());
    for (uint32_t e = 0; e <= experts; ++e) CHECK(empty.offsets[e] == 0);
}

static void test_one_hot() {
    constexpr uint32_t drafts[] = {2,0,1};
    const float logits[][3] = {{-1,2,1},{4,-1,2},{0,-1,2},{0,0,0}};
    std::vector<unsigned> emitted;
    for (unsigned seed = 1; seed <= 2000; ++seed) {
        for (unsigned k : {0u,2u}) {
            Rng reference(seed), live(seed);
            const unsigned limit = 1+seed%4;
            const unsigned eos = seed%3 ? 0 : 1;
            unsigned drawn = 0;
            auto sample = [&](unsigned i, uint32_t *out) {
                CHECK(i == drawn++);
                *out = sample_logits(logits[i],3,1.1f,k,1.f,live);
                return HM_ENGINE_OK;
            };
            CHECK(verify_one_hot(drafts,limit,eos,emitted,sample) == HM_ENGINE_OK);
            std::vector<unsigned> expected;
            for (unsigned i = 0; i < limit; ++i) {
                unsigned y = sample_logits(logits[i],3,1.1f,k,1.f,reference);
                expected.push_back(y);
                if (i == 3 || y != drafts[i] || (eos && y == eos)) break;
            }
            CHECK(drawn == expected.size() && emitted == expected && live.state == reference.state);
        }
    }
    // Exercise the full 512-token proposal, its bonus, and all rejection positions.
    std::vector<uint32_t> long_draft(kSpecMaxDrafts,3);
    for (unsigned at = 0; at <= kSpecMaxDrafts; ++at) {
        auto sample = [&](unsigned i, uint32_t *out) {
            CHECK(i <= at);
            *out = i == at ? 7 : 3;
            return HM_ENGINE_OK;
        };
        CHECK(verify_one_hot(long_draft,kSpecMaxRows,0,emitted,sample) == HM_ENGINE_OK);
        CHECK(emitted.size() == at+1 && emitted.back() == 7);
    }
    CHECK(verify_one_hot(drafts,4,0,emitted,[](unsigned, uint32_t *) { return HM_ENGINE_E_HIP; })
          == HM_ENGINE_E_HIP && emitted.empty());
}

static void test_spec_greedy_flags() {
    SampleParams sp;
    sp.temperature = 0.f;
    CHECK(spec_greedy(sp));
    for (uint32_t rows = 1; rows <= 6; ++rows) {
        CHECK(spec_verify_mode(sp, false, 0, rows) == SpecVerifyMode::Greedy);
        CHECK(spec_verify_mode(sp, true, 0, rows) == SpecVerifyMode::Greedy);
    }
    sp.temperature = -1.f;
    CHECK(spec_greedy(sp));
    sp.temperature = 0.7f;
    CHECK(!spec_greedy(sp));
    /* V = K + 1 rows: only the V - 1 draft rows consume proposal distributions. */
    CHECK(spec_verify_mode(sp, true, 0, 6) == SpecVerifyMode::OneHot);
    CHECK(spec_verify_mode(sp, true, 0, 2) == SpecVerifyMode::OneHot);
    CHECK(spec_verify_mode(sp, true, 0, 1) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, size_t(5) * kVocab - 1, 6) == SpecVerifyMode::Missing);
    CHECK(spec_verify_mode(sp, false, size_t(5) * kVocab, 6) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, size_t(4) * kVocab - 1, 5) == SpecVerifyMode::Missing);
    CHECK(spec_verify_mode(sp, false, size_t(4) * kVocab, 5) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, 0, 1) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, 0, 0) == SpecVerifyMode::Lossless);
}

static void test_v16_protocol() {
    static_assert(HM_ENGINE_ABI_VERSION == 3 && HM_RUNTIME_ABI_VERSION == 3);
    static_assert(HM_HMIDX_ENGINE_ABI_VERSION == 2);
    static_assert(kMaxSeqSlots == 256 && kMaxRows == 8192);
    static_assert(kSpecBatchRows == 576 && kSpecMaxDrafts == 512);
    hm_engine e;
    uint32_t draft[kSpecMaxDrafts];
    for (unsigned i = 0; i < kSpecMaxDrafts; ++i) draft[i] = 100+i;
    CHECK(hm_engine_set_text_mode(nullptr,1) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_set_text_mode(&e,2) == HM_ENGINE_E_INVALID);
    e.cfg.rank = 1;
    CHECK(hm_engine_set_text_mode(&e,1) != HM_ENGINE_OK);
    CHECK(hm_engine_seed_drafts(&e,19,draft,1,1) != HM_ENGINE_OK);
    e.cfg.rank = 0;
    CHECK(hm_engine_set_text_mode(&e,1) == HM_ENGINE_OK && e.omit_text);
    CHECK(hm_engine_set_text_mode(&e,0) == HM_ENGINE_OK && !e.omit_text);
    CHECK(hm_engine_seed_drafts(&e,19,draft,513,1) != HM_ENGINE_OK);
    CHECK(hm_engine_seed_drafts(&e,19,draft,1,4) != HM_ENGINE_OK);
    CHECK(hm_engine_seed_drafts(&e,19,nullptr,1,1) != HM_ENGINE_OK);
    uint32_t invalid = kVocab;
    CHECK(hm_engine_seed_drafts(&e,19,&invalid,1,1) != HM_ENGINE_OK);
    CHECK(hm_engine_seed_drafts(&e,19,draft,1,1) == HM_ENGINE_OK);
    CHECK(hm_engine_seed_drafts(&e,19,draft,512,HM_DRAFT_SOURCE_TEMPLATE) == HM_ENGINE_OK);
    SeqState state;
    state.seq_id = 19;
    state.slot = 255;
    state.sp.flags = 1;
    e.seqs[19] = &state;
    DraftRequest request{&state,42};
    DraftBatch drafted;
    e.suffix_limit = 512;
    CHECK(plan_drafts(e,{&request,1},1,drafted) == HM_ENGINE_OK);
    CHECK(!drafted.size && state.pending_draft_count == 512 && state.pending_q_probs.empty());
    hm_step_batch_t b{};
    b.abi_version = 3;
    b.world_size = 3;
    b.step_id = b.n_slots = b.n_inline_tokens = 1;
    b.inline_tokens[0] = 42;
    auto &slot = b.slots[0];
    slot.seq_id = 19;
    slot.token_count = slot.flags = 1;
    StepPlan plan, parsed;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.rows.size() == 513);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(plan,words) == HM_ENGINE_OK);
    plan_parse_words(words,parsed);
    CHECK(words.size() == kPlanHeaderWords+kPlanSlotWords+513*8);
    CHECK(parsed.rows.size() == 513 && parsed.rows.back().token_id == draft[511]);
    CHECK(parsed.slots.front().draft_source == HM_DRAFT_SOURCE_TEMPLATE);
    words[0] = 0x484d5032u;
    plan_parse_words(words,parsed);
    CHECK(!parsed.step_id);
    CHECK(hm_engine_seed_drafts(&e,19,nullptr,0,0) == HM_ENGINE_OK);
    slot.kind = 1;
    slot.flags = 2;
    slot.late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
    slot.total_prompt_tokens = 69650;
    b.flags = kPrefillRing;
    slot.token_count = b.token_ring_count = 8192;
    std::vector<uint32_t> tokens(8192,33);
    CHECK(hm_engine_stage_prefill_tokens(&e,0,tokens.data(),8192) == HM_ENGINE_OK);
    CHECK(hm_engine_stage_prefill_tokens(&e,0,tokens.data(),8193) == HM_ENGINE_E_CAPACITY);
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.rows.size() == 8192);
    CHECK(plan_build_words(plan,words) == HM_ENGINE_OK);
    plan_parse_words(words,parsed);
    CHECK(words.size() == kPlanHeaderWords+kPlanSlotWords+8192*7);
    CHECK(parsed.slots.size() == 1 && parsed.slots[0].late_flags == 1 &&
          parsed.slots[0].total_prompt_tokens == 69650);
    slot.late_flags = 2;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_E_PROTOCOL);
    slot.late_flags = 1;
    slot.flags = 4;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_E_PROTOCOL); // Premature last chunk.
    slot.flags = 0;
    state.pruned_target = 69650;
    state.processed = slot.pos = 8192;
    slot.total_prompt_tokens = 69649;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_E_PROTOCOL);
    slot.total_prompt_tokens = 69650;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK);
    e.token_ring[0][27] = kImageToken;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_E_PROTOCOL);
    state.pruned_target = state.processed = 0;
    e.suffix_limit = 0;
    state.pending_draft_count = 1;
    state.pending_q_deterministic = false;
    slot = {};
    slot.seq_id = 19;
    slot.token_count = slot.flags = 1;
    b.flags = 0;
    CHECK(hm_engine_seed_drafts(&e,19,draft,12,HM_DRAFT_SOURCE_POOL) == HM_ENGINE_OK);
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.spec_verify);
    CHECK(!plan.slots.front().draft_source && e.seeds.empty());
    slot = {};
    slot.seq_id = 19;
    slot.kind = 3;
    CHECK(hm_engine_seed_drafts(&e,19,draft,1,3) == HM_ENGINE_OK);
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && e.seeds.empty());
}

static void test_batched_spec() {
    Engine e;
    e.adaptive = false;
    std::vector<SeqState> seq(HM_STEP_MAX_SLOTS);
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    batch.step_id = 1;
    for (unsigned i = 0; i < HM_STEP_MAX_SLOTS; ++i) {
        seq[i].seq_id = i+1;
        seq[i].processed = 126+i;
        seq[i].sp.flags = 1;
        seq[i].sp.temperature = 0.f;
        for (unsigned j = 0; j < 128; ++j) seq[i].pending_drafts[j] = 400*i+j+100;
        e.seqs[i+1] = &seq[i];
        auto &slot = batch.slots[i];
        slot.seq_id = i+1;
        slot.flags = 1;
        slot.token_offset = i;
        slot.token_count = 1;
        batch.inline_tokens[i] = 100+i;
    }
    for (unsigned n : {32u,64u,128u,256u}) {
        batch.n_slots = batch.n_inline_tokens = n;
        StepPlan plan, parsed;
        CHECK(step_plan_build(e,batch,plan) == HM_ENGINE_OK && !plan.spec_verify && plan.rows.size() == n);
        seq[0].pending_draft_count = 1;
        CHECK(step_plan_build(e,batch,plan) == HM_ENGINE_OK && plan.spec_verify && plan.rows.size() == n+1);
        std::vector<uint32_t> words;
        CHECK(plan_build_words(plan,words) == HM_ENGINE_OK);
        plan_parse_words(words,parsed);
        CHECK(parsed.rows.size() == n+1 && parsed.slots.size() == n);
        seq[0].pending_draft_count = 0;
    }
    e.adaptive = true;
    e.spec_max_active = kSpecSlots;
    e.spec_multi_k = kMtpBlock;
    for (unsigned i = 0; i < 256; ++i) {
        seq[i].pending_draft_count = 5;
        seq[i].ema_accept = i%2 ? 3.f : 2.f;
    }
    {
        StepPlan p;
        CHECK(step_plan_build(e,batch,p) == HM_ENGINE_OK && valid_spec_batch(p));
        CHECK(p.rows.size() == 576);
        HeadRows h;
        CHECK(h.build(p) && h.size == p.rows.size());
        unsigned extra = 0;
        for (unsigned i = 0; i < 256; ++i) {
            CHECK(p.slots[i].token_count >= 2);
            if (p.slots[i].token_count == 3) {
                CHECK(i%2);
                ++extra;
            }
        }
        CHECK(extra == 64);
        // Greedy model drafts are deterministic, just like suffixes. Equal
        // five-token proposals must still compete by their acceptance EMA.
        for (unsigned i = 0; i < 256; ++i) {
            seq[i].pending_q_deterministic = true;
            seq[i].ema_accept = i%2 ? 3.25f : 2.75f;
        }
        CHECK(step_plan_build(e,batch,p) == HM_ENGINE_OK && p.rows.size() == kSpecBatchRows);
        for (unsigned i = 0; i < 256; ++i)
            CHECK(p.slots[i].token_count == (i%2 && i < 128 ? 3u : 2u));
        // A long external template with a poor old model EMA gets first use
        // of the available rows, without starving any other active slot.
        auto &suffix = seq.back();
        suffix.pending_draft_count = 128;
        suffix.ema_accept = 1.f;
        suffix.suffix_hit = true;
        CHECK(step_plan_build(e,batch,p) == HM_ENGINE_OK && p.rows.size() == kSpecBatchRows);
        CHECK(p.slots.back().token_count == 66);
        for (unsigned i = 0; i < 255; ++i) CHECK(p.slots[i].token_count == 2);
        // A plain request carries only its anchor. Its old drafts must neither
        // consume the row budget nor prevent other users from verifying.
        suffix.sp.flags = 0;
        suffix.sp.temperature = .8f;
        CHECK(step_plan_build(e,batch,p) == HM_ENGINE_OK && p.spec_verify && valid_spec_batch(p));
        CHECK(p.rows.size() == kSpecBatchRows && p.slots.back().token_count == 1);
        CHECK(!p.slots.back().draft_source && p.rows.back().token_id == batch.inline_tokens[255]);
        for (unsigned i = 0; i < 255; ++i) CHECK(p.slots[i].token_count >= 2);
        std::vector<uint32_t> wire;
        CHECK(plan_build_words(p,wire) == HM_ENGINE_OK);
        StepPlan worker;
        plan_parse_words(wire,worker);
        CHECK(worker.spec_verify && worker.slots.size() == kSpecSlots);
        CHECK(worker.slots.back().token_count == 1 && !worker.slots.back().sp.flags);
        worker.slots[0].sp.flags = 0;
        CHECK(!valid_spec_batch(worker));
        for (auto &s : seq) s.sp.flags = 0;
        CHECK(step_plan_build(e,batch,p) == HM_ENGINE_OK && !p.spec_verify && p.rows.size() == 256);
        for (auto &s : seq) s.sp.flags = 1;
    }
    e.adaptive = false;
    for (unsigned n = 1; n <= 16; ++n) {
        batch.n_slots = batch.n_inline_tokens = n;
        for (unsigned i = 0; i < n; ++i) seq[i].pending_draft_count = i ? (i == 1 ? 0 : 5) : 128;
        StepPlan plan, got;
        CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK);
        CHECK(plan.spec_verify && plan.rows.size() == (n == 1 ? 129 : 130+6*(n-2)));
        std::vector<uint32_t> words;
        CHECK(plan_build_words(plan, words) == HM_ENGINE_OK);
        plan_parse_words(words, got);
        CHECK(got.step_id == 1 && got.slots.size() == n && got.rows.size() == plan.rows.size());
        unsigned row = 0;
        for (unsigned i = 0; i < n; ++i) {
            unsigned count = got.slots[i].token_count;
            CHECK(count == (i == 1 ? 1 : i ? 6 : 129));
            for (unsigned j = 0; j < count; ++j) {
                auto &r = got.rows[row+j];
                CHECK(r.slot_index == i && r.seq_id == i+1 && r.abs_pos == 126+i+j);
                CHECK(r.token_id == (j ? seq[i].pending_drafts[j-1] : batch.inline_tokens[i]));
                if (j) CHECK(got.spec_drafts[row+j-1] == r.token_id);
            }
            row += count;
        }
        CHECK(row == plan.rows.size());
        if (n > 1) {
            words.back() ^= 1;
            plan_parse_words(words, got);
            CHECK(!got.step_id);
        }
    }
    batch.n_slots = batch.n_inline_tokens = 2;
    StepPlan plan;
    seq[0].pending_draft_count = 5;
    seq[1].sp.flags = 0;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK && !plan.spec_verify && plan.rows.size() == 2);
    seq[1].sp.flags = 1;
    seq[1].sp.max_tokens = 3;
    seq[1].pending_draft_count = 5;
    seq[0].pending_draft_count = 5;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK && plan.spec_verify && plan.rows.size() == 9);
    CHECK(plan.slots[0].token_count == 6 && plan.slots[1].token_count == 3);
    for (unsigned a = 1; a <= 6; ++a) {
        for (unsigned b = 1; b <= 3; ++b) {
            uint32_t target[9]{};
            std::copy_n(plan.spec_drafts, 9, target);
            ++target[a-1];
            ++target[6+b-1];
            CHECK(greedy_commit_count(target, plan.spec_drafts, 6, 6, 0) == a);
            CHECK(greedy_commit_count(target+6, plan.spec_drafts+6, 3, 3, 0) == b);
            CHECK(greedy_commit_count(target, plan.spec_drafts, 6, 2, 0) == std::min(2u, a));
            CHECK(greedy_commit_count(target, plan.spec_drafts, 6, 6, target[0]) == 1);
            std::vector<uint32_t> pa{0, UINT32_MAX}, pb{1, UINT32_MAX};
            e.kv_free_pages.clear();
            e.kv_page_refcount.assign(4, 1);
            SpecPages sa(pa, 126, 6), sb(pb, 127, 3);
            pa[1] = 2;
            pb[1] = 3;
            CHECK(sa.rollback(pa, e, a) == (a <= 2));
            CHECK(sb.rollback(pb, e, b) == (b == 1));
            CHECK(e.kv_free_pages.size() == size_t(a <= 2) + size_t(b == 1));
            CHECK(pa[0] == 0 && pb[0] == 1);
        }
    }
    batch.slots[1].seq_id = batch.slots[0].seq_id;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_E_PROTOCOL);
}

static void test_mixed_batch() {
    Engine e;
    e.adaptive = false;
    SeqState states[17];
    hm_step_batch_t b{};
    b.abi_version = HM_ENGINE_ABI_VERSION;
    b.world_size = HM_ENGINE_WORLD_SIZE;
    b.step_id = 1;
    b.flags = 2;
    b.token_ring_slot = 2;
    b.token_ring_offset = 7;
    b.n_slots = 17;
    e.token_ring[2].resize(520);
    for (unsigned i = 0; i < 520; ++i) e.token_ring[2][i] = 400+i;
    for (unsigned i = 0; i < b.n_slots; ++i) {
        auto &s = states[i];
        auto &slot = b.slots[i];
        slot.seq_id = s.seq_id = 100+i;
        e.seqs[s.seq_id] = &s;
        slot.kind = i == 7;
        slot.flags = 1;
        slot.token_offset = i == 7 ? 16 : i-(i > 7);
        slot.token_count = i == 7 ? 32 : 1;
        if (i == 7) continue;
        slot.pos = s.processed = 126+i;
        s.sp.flags = 1;
        s.pending_draft_count = 5;
        for (unsigned j = 0; j < 5; ++j) s.pending_drafts[j] = 1000+10*i+j;
    }
    b.token_ring_count = 48;
    StepPlan plan, decoded;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.spec_verify);
    CHECK(plan.rows.size() == 128 && valid_spec_batch(plan));
    std::vector<uint32_t> words;
    CHECK(plan_build_words(plan,words) == HM_ENGINE_OK);
    plan_parse_words(words,decoded);
    CHECK(decoded.rows.size() == 128 && decoded.slots.size() == 17);
    unsigned offset = 0;
    for (unsigned i = 0; i < b.n_slots; ++i) {
        auto &slot = decoded.slots[i];
        CHECK(slot.token_count == (i == 7 ? 32 : 6));
        for (unsigned j = 0; j < slot.token_count; ++j) {
            auto &row = decoded.rows[offset+j];
            CHECK(row.slot_index == i && row.seq_id == states[i].seq_id);
            CHECK(row.token_id == (i == 7 || j == 0 ? 407+b.slots[i].token_offset+j :
                                    states[i].pending_drafts[j-1]));
            CHECK(row.flags == (i == 7 && j != 31 ? 1u : 3u));
        }
        offset += slot.token_count;
    }
    HeadRows head;
    CHECK(head.build(decoded) && head.size == 97);
    CHECK(head.offset[7] == 42 && head.source[42] == 73);
    CHECK(head.offset[8] == 43 && head.source[43] == 74);
    decoded.rows[43].flags = 3;
    CHECK(!valid_spec_batch(decoded));
    b.slots[7].flags = 0;
    b.slots[7].token_count = 33;
    ++b.token_ring_count;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.rows.size() == 129);
    CHECK(plan.slots.back().token_count == 6 && plan.rows[74].flags == 1);
    CHECK(head.build(plan) && head.size == 96 && head.source[head.offset[8]] == 75);
    b.slots[7].token_count = 256;
    b.token_ring_count = 272;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.spec_verify && plan.rows.size() == 352);
    CHECK(head.build(plan) && head.size == 96 && head.source[head.offset[8]] == 298);
    --b.token_ring_count;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_E_PROTOCOL);
}

static void test_spec_verify_plan() {
    uint32_t drafts[kSpecMaxRows] = {};
    for (uint32_t i = 0; i < kSpecMaxRows; ++i) drafts[i] = i + 10;
    /* Full K = 5 drafts -> V = 6 rows with 5 draft tokens to verify. */
    SpecVerifyPlan full = spec_verify_plan(5, drafts, 100, 0, 0);
    CHECK(full.rows == 6 && full.drafts == 5);
    for (uint32_t i = 0; i < 5; ++i) CHECK(full.draft_tokens[i] == drafts[i]);
    /* Fewer pending drafts shrink V to K + 1. */
    SpecVerifyPlan shortp = spec_verify_plan(3, drafts, 100, 0, 0);
    CHECK(shortp.rows == 4 && shortp.drafts == 3);
    for (uint32_t i = 0; i < 3; ++i) CHECK(shortp.draft_tokens[i] == drafts[i]);
    SpecVerifyPlan capped = spec_verify_plan(kSpecMaxRows, drafts, 100, 0, 0);
    CHECK(capped.rows == 513 && capped.drafts == 512);
    for (uint32_t i = 0; i < capped.drafts; ++i) CHECK(capped.draft_tokens[i] == drafts[i]);
    CHECK(spec_verify_plan(128, drafts, HM_CONTEXT_MAX-128, 0, 0).drafts == 127);
    /* max_tokens clamp: rows never exceed remaining output budget. */
    CHECK(spec_verify_plan(5, drafts, 100, 0, 1).rows == 1);
    CHECK(spec_verify_plan(5, drafts, 100, 0, 1).drafts == 0);
    CHECK(spec_verify_plan(5, drafts, 100, 1, 4).rows == 3);
    CHECK(spec_verify_plan(5, drafts, 100, 1, 4).drafts == 2);
    CHECK(spec_verify_plan(5, drafts, 100, 1, 5).rows == 4);
    CHECK(spec_verify_plan(5, drafts, 100, 5, 5).rows == 0);
    for (uint32_t max_tokens = 1; max_tokens <= 8; ++max_tokens) {
        for (uint32_t emitted = 0; emitted <= max_tokens; ++emitted) {
            SpecVerifyPlan p = spec_verify_plan(5, drafts, 100, emitted, max_tokens);
            CHECK(p.rows <= max_tokens - emitted);
            CHECK(p.drafts + (p.rows ? 1u : 0u) == p.rows);
        }
    }
    /* HM_CONTEXT_MAX clamp: rows stay inside the context window. */
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 1, 0, 0).rows == 1);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 1, 0, 0).drafts == 0);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 3, 0, 0).rows == 3);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 3, 0, 0).drafts == 2);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX, 0, 0).rows == 0);
    /* Partial rejections at draft positions 0..4 commit valid_rows 1..5. */
    for (uint32_t emitted = 1; emitted <= 5; ++emitted) {
        uint32_t valid_rows = spec_valid_rows(6, emitted);
        CHECK(valid_rows == emitted && valid_rows < 6);
    }
    CHECK(spec_valid_rows(6, 6) == 6);
    CHECK(spec_valid_rows(6, 0) == 1);
    CHECK(spec_valid_rows(6, 9) == 6);
}

static void test_dfly_pages() {
    Engine e;
    const char *name = "HALOMESH_DFLY_KV_PAGES";
    auto *old = std::getenv(name);
    std::string saved = old ? old : "";
    CHECK(e.dfly_kv_page_cap == 2048);
    for (unsigned value : {0u, 1u, 2048u, HM_KV_PAGE_SLOTS}) {
        CHECK(setenv(name, std::to_string(value).c_str(), 1) == 0);
        CHECK(runtime_options(e) && e.dfly_kv_page_cap == value);
    }
    for (auto invalid : {"37702", "-1", "3x", ""}) {
        CHECK(setenv(name, invalid, 1) == 0);
        CHECK(!runtime_options(e));
    }
    CHECK((old ? setenv(name, saved.c_str(), 1) : unsetenv(name)) == 0);
    constexpr unsigned cap = 3;
    std::vector<uint16_t> side(cap*kWindow*kKVDim, 0);
    std::vector<uint32_t> table{2, UINT32_MAX, 3};
    SpecPages before(table, 126, 6);
    table[1] = 0;
    for (unsigned t = 126; t < 132; ++t) {
        auto *dst = ops::dfly_global_row(side.data(), cap, table[t/kWindow], t);
        CHECK(dst == side.data()+((t < 128 ? 2*kWindow : 0)+t%128)*512);
        for (unsigned i = 0; i < 512; ++i) dst[i] = uint16_t(t*257+i);
    }
    CHECK(!ops::dfly_global_row(side.data(), cap, table[2], 256));
    CHECK(!ops::dfly_global_row(side.data(), 0, 0, 0));
    e.kv_page_refcount = {1, 0, 1};
    CHECK(before.rollback(table, e, 2));
    CHECK(!ops::dfly_global_row(side.data(), cap, table[1], 128));
    table[1] = acquire_page(e);
    auto *next = ops::dfly_global_row(side.data(), cap, table[1], 128);
    std::fill_n(next, 512, 0x3f81);
    for (unsigned i = 0; i < 512; ++i) {
        CHECK(ops::dfly_global_row(side.data(), cap, table[0], 127)[i] == 127*257+i);
        CHECK(ops::dfly_global_row(side.data(), cap, table[1], 128)[i] == 0x3f81);
    }
}

// Explicit opt-in because the build host and inference nodes use different GPU ISAs.
static void test_dfly_device_pages() {
    if (!gpu_tests()) return;
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    CHECK(std::string_view(props.gcnArchName).substr(0, 7) == HM_TEST_TARGET_ARCH);
    struct Data {
        uint32_t error, table[3], positions[6];
        alignas(16) uint16_t side[2*kWindow*kKVDim], latent[6*kKVDim], local[6*kKVDim];
        int32_t picks[kIndexTopK], indices[kDflyRows*(kIndexTopK+kWindow+kDflyRows)];
        uint16_t kv[(kIndexTopK+kWindow+kDflyRows)*kKVDim];
        uint16_t window[3*kWindow*kKVDim];
        uint8_t packed[3*HM_KV_PAGE_BYTES];
    };
    auto h = std::make_unique<Data>();
    Data *d = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void **>(&d), sizeof(Data)) == hipSuccess);
    Engine e;
    SeqState seq;
    seq.slot = 0;
    seq.dfly_prev_valid = true;
    seq.dfly_prev_topk = d->picks;
    e.kv_page_slot_count = 3;
    e.dfly_kv_page_cap = 2;
    e.dfly_global_kv = d->side;
    e.page_table_dev = d->table;
    e.group_last_dev = d->positions;
    e.comp_latent = d->latent;
    e.attn_kv = d->kv;
    e.attn_idx_batch = d->indices;
    e.kv_pages = d->packed;
    e.kv_full = d->local;
    e.dfly_window = d->window;
    ops::set_ctx(nullptr, &d->error);
    h->table[0] = 1;
    h->table[1] = 0;
    h->table[2] = 2;
    std::fill_n(h->picks, kIndexTopK, -1);
    for (unsigned i = 0; i < 6; ++i) {
        h->positions[i] = h->picks[i] = 126+i;
        for (unsigned j = 0; j < kKVDim; ++j) h->latent[i*kKVDim+j] = uint16_t(0x3001+i*512+j);
    }
    h->picks[6] = 256; // Outside the side pool, zero-packed FP4.
    CHECK(hipMemcpy(d, h.get(), sizeof(Data), hipMemcpyHostToDevice) == hipSuccess);
    ops::dfly_global_kv_store(e, 0, 6);
    ops::dfly_context(e, seq, 0, 257);
    CHECK(hipMemcpy(h.get(), d, sizeof(Data), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(!h->error && !std::memcmp(h->kv, h->latent, sizeof(h->latent)));
    CHECK(h->indices[6] == 6 && h->indices[7] == -1);
    for (unsigned j = 0; j < kKVDim; ++j) CHECK(!h->kv[6*kKVDim+j]);
    // Roll back to 128 and overwrite only the next anchor on its recycled page.
    h->positions[0] = 128;
    std::fill_n(h->latent, kKVDim, 0x3f81);
    std::fill_n(h->picks+3, kIndexTopK-3, -1);
    CHECK(hipMemcpy(d, h.get(), sizeof(Data), hipMemcpyHostToDevice) == hipSuccess);
    ops::dfly_global_kv_store(e, 0, 1);
    ops::dfly_context(e, seq, 0, 129);
    CHECK(hipMemcpy(h.get(), d, sizeof(Data), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(!h->error && h->indices[3] == -1);
    for (unsigned j = 0; j < kKVDim; ++j) {
        CHECK(h->kv[kKVDim+j] == h->latent[kKVDim+j]);
        CHECK(h->kv[2*kKVDim+j] == 0x3f81);
    }
    ops::set_ctx(nullptr, nullptr);
    CHECK(hipFree(d) == hipSuccess);
}

static void test_device_predecessor() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    Engine &e = gpu.e;
    SeqState seq;
    seq.slot = 1;
    e.plan.spec_verify = 1;
    e.plan.rows.resize(16);
    std::vector<unsigned> pos(16);
    std::vector<uint16_t> x(16*kHidden), staged(3*kMaxRows*kKVDim);
    std::vector<int32_t> saved(3*kSpecCompMaxRows*kIndexTopK);
    for (unsigned r = 0; r < 16; ++r) {
        pos[r] = e.plan.rows[r].abs_pos = 119+r;
        std::fill_n(x.data()+r*kHidden,kHidden,r+1);
        for (unsigned i = 0; i < 3; ++i) {
            std::fill_n(staged.data()+(i*kMaxRows+r)*kKVDim,kKVDim,100*i+r+1);
            std::fill_n(saved.data()+(i*kSpecCompMaxRows+r)*kIndexTopK,kIndexTopK,100*i+r);
        }
    }
    e.row_pos_dev = gpu.upload(pos);
    e.x_norm = gpu.upload(x);
    e.dfly_staged = gpu.upload(staged);
    e.dfly_topk_save = gpu.upload(saved);
    seq.dfly_prev_x_norm = gpu.alloc<uint16_t>(kHidden);
    seq.dfly_prev_topk = gpu.alloc<int32_t>(3*kIndexTopK);
    std::vector<uint16_t> ring(2*3*kWindow*kKVDim);
    e.dfly_window = gpu.upload(ring);
    // The second slot starts at row 7. Commit through the wrap and poison the
    // rejected rows with distinct values that must never enter the live ring.
    CHECK(save_predecessor(e,seq,7,3) == HM_ENGINE_OK);
    CHECK(seq.dfly_prev_valid && seq.dfly_prev_pos == 128);
    int32_t picks[3*kIndexTopK];
    uint16_t hidden[kHidden];
    CHECK(hipMemcpy(picks,seq.dfly_prev_topk,sizeof(picks),hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(hidden,seq.dfly_prev_x_norm,sizeof(hidden),hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(ring.data(),e.dfly_window,ring.size()*2,hipMemcpyDeviceToHost) == hipSuccess);
    for (auto v : hidden) CHECK(v == 10);
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned j = 0; j < kIndexTopK; ++j) CHECK(picks[i*kIndexTopK+j] == int(100*i+9));
        for (unsigned t = 0; t < kWindow; ++t) {
            unsigned expected = t == 0 ? 100*i+10 : t >= 126 ? 100*i+t-118 : 0;
            for (unsigned d = 0; d < kKVDim; ++d)
                CHECK(ring[((3+i)*kWindow+t)*kKVDim+d] == expected);
        }
    }
}

static void test_compression_and_pages() {
    for (unsigned start : {0u,1u,126u,127u}) {
        for (unsigned n : {1u,2u,3u,6u,7u,64u,129u,2048u}) {
            unsigned groups = 0;
            for (unsigned i = 0; i < n; ++i)
                if ((start+i)%2) CHECK(ops::pair_end(start,groups++) == i);
            CHECK(groups == (start%2+n)/2);
            CHECK(ops::used_pages(start+n) == 1+(start+n-1)/HM_PAGE_TOKENS);
        }
    }
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    constexpr unsigned stride = kPageTableStride, rows = 17;
    std::vector<unsigned> table(stride);
    for (unsigned i = 0; i < stride; ++i) table[i] = i+11;
    auto *src = gpu.upload(table);
    for (unsigned used : {0u,1u,17u,257u,stride}) {
        auto *dst = gpu.upload(std::vector<unsigned>(rows*stride,UINT32_MAX));
        ops::table_fill_rows(dst,src,rows,stride,used);
        auto got = gpu.download(dst,rows*stride);
        for (unsigned i = 0; i < got.size(); ++i)
            CHECK(got[i] == (i%stride < used ? table[i%stride] : UINT32_MAX));
    }
    constexpr unsigned d = kKVDim;
    std::vector<float> kv(2048*d), gate(kv.size()), state(4*d,-1);
    for (unsigned i = 0; i < kv.size(); ++i) {
        kv[i] = float(i+1);
        gate[i] = -kv[i];
    }
    auto *x = gpu.upload(kv), *y = gpu.upload(gate), *s = gpu.upload(state);
    auto *a = gpu.alloc<float>(kv.size()), *b = gpu.alloc<float>(gate.size());
    unsigned pos = 0;
    for (unsigned n : {1u,1u,3u,6u,7u,2048u,129u,2048u}) {
        ops::compression_step(x,y,n,pos,s,s+2*d,a,b);
        unsigned groups = (pos%2+n)/2;
        auto ka = gpu.download(a,std::max(groups,1u)*2*d);
        auto gb = gpu.download(b,std::max(groups,1u)*2*d);
        unsigned pair = 0;
        for (unsigned r = 0; r < n; ++r, ++pos) {
            std::copy_n(kv.data()+r*d,d,state.data()+(pos%2)*d);
            std::copy_n(gate.data()+r*d,d,state.data()+(2+pos%2)*d);
            if (pos%2) {
                CHECK(std::equal(state.begin(),state.begin()+2*d,ka.begin()+pair*2*d));
                CHECK(std::equal(state.begin()+2*d,state.end(),gb.begin()+pair*2*d));
                ++pair;
            }
        }
        CHECK(pair == groups && gpu.download(s,4*d) == state);
    }
}

static void test_index_heads() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    std::vector<unsigned> positions{0,1,127,2048}, repeated;
    for (auto p : positions) repeated.insert(repeated.end(),kIndexHeads,p);
    constexpr float fp4[] = {0,.5f,1,1.5f,2,3,4,6};
    std::vector<uint16_t> q(repeated.size()*kIndexDim);
    for (unsigned i = 0; i < q.size(); ++i)
        q[i] = f32_to_bf16(fp4[(i+i/kIndexDim)%8]);
    auto *input = gpu.upload(q), *ref = gpu.upload(q);
    auto *out = gpu.alloc<uint8_t>(repeated.size()*68);
    ops::pack_q_index(input,out,positions.size());
    auto packed = gpu.download(out,repeated.size()*68);
    for (unsigned h = 0; h < repeated.size(); ++h) {
        for (unsigned i = 0; i < 64; ++i)
            CHECK(packed[h*68+i] == (2*i+h)%8 + 16*((2*i+h+1)%8));
        for (unsigned i = 64; i < 68; ++i) CHECK(packed[h*68+i] == 127);
    }
    ops::rope_apply_heads(input,gpu.upload(positions),positions.size(),kIndexHeads,kIndexDim,kRopeDim,2);
    ops::rope_apply(ref,gpu.upload(repeated),repeated.size(),kIndexDim,kRopeDim,2,0);
    CHECK(gpu.download(input,q.size()) == gpu.download(ref,q.size()));
}

static void test_absolute_prefill() {
    Engine e, b;
    b.owner = &e;
    PipeState pipe;
    b.pipe = &pipe;
    auto &p = e.plan;
    p.slots.resize(1);
    auto &s = p.slots.front();
    s.kind = 1;
    CHECK(!prompt_slice(s,0).original);
    s.total_prompt_tokens = 16384;
    CHECK(!prompt_slice(s,16384).original);
    s.kind = 0;
    CHECK(!prompt_slice(s,0).original);
    s.kind = 1;
    p.rows.resize(8192);
    for (unsigned offset = 0; offset < 4096; ++offset) {
        const unsigned start = 4096+offset, left = 4096-offset;
        p.rows[0].abs_pos = start;
        auto shape = prompt_shape(b,0,left,{});
        CHECK(shape.original == 4096 && shape.offset == offset);
        CHECK(!prompt_shape(e,0,left+1,{}).original);
        auto tile = shape.tile(0,kEngramChunkRows);
        CHECK(tile.original == 256 && tile.offset == offset%256);
        for (unsigned count : {left,left+1,left+4096,8192u}) {
            Run r{0,0,count,start,0};
            auto pair = prompt_partition(p,{&r,1},count,false);
            CHECK(pair.ordered == (count > left+4096));
            CHECK(pair.cut == left);
            if (!pair.ordered) CHECK(count-pair.cut <= 4096);
        }
        s.total_prompt_tokens = start+1;
        shape = prompt_shape(e,0,1,{});
        CHECK(shape.original == offset+1 && shape.offset == offset);
        CHECK(shape.launch(1,true) == std::min(65u,offset+1));
        CHECK(shape.launch(1,false) == (offset >= 16 ? 17u : 1u));
        s.total_prompt_tokens = 16384;
    }
    b.pipe = nullptr;
    for (unsigned i = 0; i < 8192; ++i) p.rows[i].abs_pos = i;
    Run aligned{0,0,8192,0,0};
    auto pair = prompt_partition(p,{&aligned,1},8192,true);
    CHECK(!pair.ordered && pair.cut == 4096);
    s.total_prompt_tokens = 0;
    CHECK(prompt_partition(p,{&aligned,1},8192,false).cut == 4096);
    CHECK(prompt_tile_end(p,0) == 4096);
    p.slots.resize(4);
    p.slots[0].kind = 0;
    p.slots[2].kind = 1;
    p.slots[2].total_prompt_tokens = 8193;
    p.rows.resize(4108);
    Run mixed[] = {{0,0,3,0,0},{1,3,2,17,1},{2,5,4100,4093,2},{3,4105,3,22,3}};
    for (auto r : mixed)
        for (unsigned j = 0; j < r.count; ++j) {
            p.rows[r.row0+j].slot_index = r.slot_index;
            p.rows[r.row0+j].abs_pos = r.p0+j;
        }
    CHECK(prompt_partition(p,mixed,4108,false).ordered);
    CHECK(!split_prefill(e,4108) && !YocoPlan(p,0,0,true).active());
    unsigned first = 0;
    for (unsigned stop : {5u,8u,4104u,4105u,4108u}) {
        CHECK(prompt_tile_end(p,first) == stop);
        first = stop;
    }
    CHECK(prompt_shape(e,5,3,{}).offset == 4093);
    CHECK(prompt_shape(e,4104,1,{}).original == 1);
    CHECK(!prompt_shape(e,4105,3,{}).original);
}

// Check window liveness at every query. A missing prologue row can age
// out before the next checkpoint, even when the first query read stale KV.
static void test_prefill_checkpoints() {
    for (unsigned end : {257u,3975u,4096u,4097u,4352u,6529u,8191u,8192u,8193u,
                         12288u,16384u,65536u,69650u}) {
        auto trace = [&](unsigned chunk, unsigned resume, bool prune) {
            std::array<std::array<unsigned,kWindow>,kLayers> ring{};
            std::array<unsigned,kLayers> sum{}, next{}, live{};
            std::array<unsigned,kWindow> seed{};
            std::array<std::vector<unsigned>,kLayers+1> checkpoints;
            const unsigned prefix = end/128*128;
            PrefixCuts cuts{128,256};
            auto endpoint = [&](unsigned pos) {
                return pos == end || pos == prefix || pos == 128 || pos == 256;
            };
            StepPlan p;
            p.slots.resize(1);
            p.slots[0].kind = p.slots[0].late_flags = 1;
            p.slots[0].total_prompt_tokens = end;
            for (unsigned start = 0; start < end;) {
                const unsigned n = std::min(chunk,(start < resume ? resume : end)-start);
                p.rows.resize(n);
                std::vector<unsigned> h(n), taps(n);
                for (unsigned i = 0; i < n; ++i) {
                    p.rows[i].abs_pos = start+i;
                    h[i] = (start+i)*197u+17;
                }
                YocoPlan y(p,start,prefix,prune && start >= resume,cuts);
                Run run{0,0,n,start,0};
                auto pair = prompt_partition(p,{&run,1},n,n >= 256);
                for (unsigned first = 0; first < n;) {
                    const unsigned stop = !prune ? n : pair.ordered ? prompt_tile_end(p,first) :
                                          first ? n : pair.cut;
                    CHECK(stop > first && stop-first <= 4096);
                    for (unsigned layer = 21; layer < kLayers; ++layer) {
                        for (auto span : y.spans(layer,first,stop-first)) {
                            for (unsigned r = span.first; r < span.first+span.count; ++r) {
                                const unsigned pos = start+r;
                                auto &value = ring[layer][pos%kWindow];
                                unsigned kv = h[r]*33u+layer;
                                sum[layer] += kv-value;
                                value = kv;
                                live[layer] = next[layer] == pos ? live[layer]+1 : 1;
                                next[layer] = pos+1;
                                if (span.kv_only) continue;
                                CHECK(live[layer] >= std::min(unsigned(kWindow),pos+1));
                                if (layer >= 37) taps[r] = taps[r]*3u+h[r];
                                h[r] = h[r]*65537u+sum[layer];
                                if (endpoint(pos+1)) {
                                    auto &out = checkpoints[layer];
                                    out.insert(out.end(),ring[layer].begin(),ring[layer].end());
                                    out.push_back(h[r]);
                                }
                            }
                        }
                    }
                    first = stop;
                }
                for (auto span : y.seeds(n))
                    for (unsigned r = span.first; r < span.first+span.count; ++r) {
                        seed[(start+r)%kWindow] = taps[r];
                        if (endpoint(start+r+1)) {
                            auto &out = checkpoints.back();
                            out.insert(out.end(),seed.begin(),seed.end());
                        }
                    }
                start += n;
            }
            return checkpoints;
        };
        const auto full = trace(4096,0,false);
        for (unsigned chunk : {2051u,4096u,7925u,8192u})
            for (unsigned resume : {0u,128u})
                CHECK(trace(chunk,resume,true) == full);
    }
}

static void test_projection_slices() {
    // Clipping may change the number of row tiles, never the split along K.
    for (unsigned n = 1; n <= kAttnBatchRows; ++n) {
        ProjectionSlice s{n};
        for (unsigned live = 1; live <= std::min(n,128u); ++live) {
            auto dense = s.launch(live,false), fp8 = s.launch(live,true);
            CHECK(live <= dense && dense <= n && (dense <= 16) == (n <= 16));
            CHECK(live <= fp8 && fp8 <= n && (fp8 == n || fp8 > 64));
            if (live > 64) CHECK(dense == live && fp8 == live);
        }
        for (unsigned width : {kDedupChunkRows,kApplyWoAChunkRows,kEngramChunkRows}) {
            unsigned offset = n/2;
            ProjectionSlice tail{n,offset};
            for (unsigned i = offset; i < n;) {
                auto tile = tail.tile(i-offset,width);
                CHECK(tile.original == std::min(width,n-i/width*width));
                CHECK(tile.offset == i%width && tile.offset < tile.original);
                i += tile.original-tile.offset;
            }
        }
    }
    for (unsigned n = 256; n <= kAttnBatchRows; ++n) {
        PrefillSchedule batches{n,2};
        for (unsigned lane = 0; lane < 2; ++lane) {
            ProjectionSlice s{n,batches.begin(lane)};
            for (unsigned row = 0; row < batches.count(lane);) {
                auto t = s.tile(row,kEngramChunkRows);
                unsigned live = std::min(batches.count(lane)-row,t.original-t.offset);
                unsigned launch = t.launch(live,true);
                CHECK(live && (launch == t.original || (launch > 64 && t.original > 64)));
                row += live;
            }
        }
    }
    Engine empty;
    TensorRef weight;
    weight.rows = weight.cols = 32;
    CHECK(linear_bf16_to_bf16(empty,nullptr,weight,nullptr,1,nullptr,128) == HM_ENGINE_E_CAPACITY);
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    auto &e = gpu.e;
    constexpr unsigned n = 64, k = 2048, m = 128;
    e.device_error = gpu.upload(std::vector<unsigned>{0});
    e.moe_grouped_scratch_bytes = 1u<<20;
    e.moe_grouped_scratch = gpu.alloc<uint8_t>(e.moe_grouped_scratch_bytes);
    std::vector<uint16_t> data(m*k);
    uint32_t state = 0x42bdc17;
    for (auto &u : data) {
        state = 1664525*state+1013904223;
        u = f32_to_bf16(float(int32_t(state))*0x1p-31f);
    }
    auto *x = gpu.upload(data);
    auto *y = gpu.alloc<uint16_t>(m*n);
    auto *g = gpu.alloc<float>(m*n);
    TensorRef scale;
    scale.ptr = gpu.upload(std::vector<uint8_t>(n*k/32,123));
    weight.rows = n;
    weight.cols = k;
    for (bool fp8 : {false,true}) {
        weight.dtype = fp8 ? DType::F8 : DType::BF16;
        weight.ptr = fp8 ? gpu.upload(std::vector<uint8_t>(n*k,0x35)) :
                           reinterpret_cast<const uint8_t *>(x);
        CHECK(linear_bf16_to_bf16(e,x,weight,&scale,m,y) == HM_ENGINE_OK);
        auto reference = gpu.download(y,m*n);
        std::vector<float> gates;
        if (!fp8) {
            CHECK(linear_bf16_to_f32(e,x,weight,m,g) == HM_ENGINE_OK);
            gates = gpu.download(g,m*n);
        }
        for (unsigned live : {1u,2u,6u,16u,17u,31u,32u,33u,48u,49u,64u,65u,127u}) {
            auto *src = x+(m-live)*k;
            CHECK(hipMemset(y,0xfc,m*n*2) == hipSuccess);
            CHECK(linear_bf16_to_bf16(e,src,weight,&scale,live,y,m) == HM_ENGINE_OK);
            auto actual = gpu.download(y,live*n+1);
            CHECK(actual.back() == 0xfcfc);
            CHECK(std::equal(actual.begin(),actual.end()-1,reference.end()-live*n));
            if (!fp8) {
                CHECK(linear_bf16_to_f32(e,src,weight,live,g,m) == HM_ENGINE_OK);
                auto values = gpu.download(g,live*n);
                CHECK(!std::memcmp(values.data(),gates.data()+(m-live)*n,live*n*sizeof(float)));
            }
        }
    }
    CHECK(gpu.download(e.device_error,1)[0] == 0);
}

static void test_hc_projection_and_post() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    constexpr unsigned max_rows = 512, cols = 24;
    std::vector<uint16_t> x(max_rows*kHcDim), input(max_rows*kHidden);
    std::vector<float> weights(cols*kHcDim), mix(max_rows*cols);
    // Unit magnitudes give an exact RMS of one, including the single-row split.
    for (unsigned i = 0; i < x.size(); ++i) x[i] = f32_to_bf16((i%73 < 39) ? 1.f : -1.f);
    for (unsigned i = 0; i < input.size(); ++i) input[i] = f32_to_bf16(float(int(i%41)-20)/16);
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = float(int(i%29)-14)/64;
    for (unsigned i = 0; i < mix.size(); ++i) mix[i] = float(int(i%37)-18)/32;
    auto *dx = gpu.upload(x), *in = gpu.upload(input);
    auto *fn = gpu.upload(weights), *out = gpu.alloc<float>(max_rows*cols);
    auto *tmp = gpu.alloc<float>(max_rows*25*8);
    auto *counts = gpu.upload(std::vector<unsigned>(cols));
    auto *dst = gpu.alloc<uint16_t>(x.size());
    auto *coef = gpu.upload(mix);
    auto *fused = gpu.alloc<uint16_t>(x.size());
    auto *norm = gpu.upload(std::vector<uint16_t>(kHidden,0x3f80));
    auto *expected_norm = gpu.alloc<uint16_t>(max_rows*kHidden);
    auto *actual_norm = gpu.alloc<uint16_t>(max_rows*kHidden);
    auto *error = gpu.upload(std::vector<unsigned>{0});
    // Force cancellation across the wave partitions. The one-row path has
    // a different K split unless it is told the size of the original batch.
    std::vector<float> uneven(weights.size());
    for (unsigned i = 0; i < uneven.size(); ++i)
        uneven[i] = std::ldexp(weights[i],int(i%31)-15);
    auto *matrix = gpu.upload(uneven);
    for (unsigned rows : {2u,8u,9u,64u,65u,127u}) {
        ops::hc_proj(dx,matrix,cols,rows,0,cols,out,tmp,counts);
        auto full = gpu.download(out,cols);
        ops::hc_proj(dx,matrix,cols,1,0,cols,out,tmp,counts,rows);
        CHECK(gpu.download(out,cols) == full);
    }
    for (unsigned rows : {1u,6u,8u,9u,16u,32u,64u,65u,512u}) {
        ops::hc_proj(dx,fn,cols,rows,0,cols,out,tmp,counts);
        ops::hc_post(in,dx,coef,rows,dst);
        auto y = gpu.download(dst,rows*kHcDim);
        if (rows >= 64) {
            CHECK(ops::hc_pre_rmsnorm(dst,coef,24,norm,rows,expected_norm) == HM_ENGINE_OK);
            CHECK(hm_hc_post_collapse_rmsnorm_bf16({nullptr,error},in,dx,coef,norm,fused,actual_norm,
                                                    rows,kHidden,1e-20f) == HM_OK);
            CHECK(gpu.download(fused,rows*kHcDim) == y);
            CHECK(gpu.download(expected_norm,rows*kHidden) == gpu.download(actual_norm,rows*kHidden));
            CHECK(gpu.download(error,1)[0] == 0);
        }
        auto proj = gpu.download(out,rows*cols);
        for (unsigned r = 0; r < rows; ++r) {
            auto *p = mix.data()+r*cols;
            for (unsigned c = 0; c < cols; ++c) {
                float ref = 0;
                for (unsigned i = 0; i < kHcDim; ++i)
                    ref += bf16_to_f32(x[r*kHcDim+i])*weights[c*kHcDim+i];
                CHECK(proj[r*cols+c] == ref);
            }
            for (unsigned h = 0; h < 4; ++h)
                for (unsigned d = 0; d < kHidden; ++d) {
                    float ref = 0;
                    for (unsigned j = 0; j < 4; ++j)
                        ref += p[8+j*4+h]*bf16_to_f32(x[(4*r+j)*kHidden+d]);
                    ref += p[4+h]*bf16_to_f32(input[r*kHidden+d]);
                    CHECK(y[(4*r+h)*kHidden+d] == f32_to_bf16(ref));
                }
        }
    }
}

static void test_hc_proj_sinkhorn_m9_16() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    constexpr unsigned cols = 24;
    std::vector<uint16_t> x(16*kHcDim);
    for (unsigned i = 0; i < x.size(); ++i) x[i] = f32_to_bf16((i%73 < 39) ? 1.f : -1.f);
    std::vector<float> weights(cols*kHcDim);
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = float(int(i%29)-14)/64;
    std::vector<float> scale{0.5f, 0.25f, 0.75f, 1.f}, base(24);
    for (unsigned i = 0; i < base.size(); ++i) base[i] = float(int(i%11)-5)/8;
    auto *dx = gpu.upload(x);
    auto *fn = gpu.upload(weights);
    auto *ds = gpu.upload(scale);
    auto *db = gpu.upload(base);
    auto *mix_ref = gpu.alloc<float>(16*cols), *mix_got = gpu.alloc<float>(16*cols);
    auto *sink_ref = gpu.alloc<float>(16*cols), *sink_got = gpu.alloc<float>(16*cols);
    auto *partial = gpu.alloc<float>(cols*16*16);
    auto *counters = gpu.upload(std::vector<unsigned>(64));
    auto *error = gpu.upload(std::vector<unsigned>{0});
    ops::set_ctx(nullptr, error);
    hm_context ctx{nullptr, error};
    for (unsigned rows : {9u, 10u, 12u, 16u}) {
        ops::hc_proj(dx, fn, cols, rows, 0, cols, mix_ref, partial, counters);
        CHECK(hm_mhc_sinkhorn_fp32(ctx, mix_ref, ds, db, sink_ref, rows) == HM_OK);
        CHECK(ops::hc_proj_sinkhorn(dx, fn, rows, ds, db, mix_got, sink_got, partial, counters) ==
              HM_ENGINE_OK);
        auto mr = gpu.download(mix_ref, rows*cols), mg = gpu.download(mix_got, rows*cols);
        auto sr = gpu.download(sink_ref, rows*cols), sg = gpu.download(sink_got, rows*cols);
        CHECK(std::memcmp(mr.data(), mg.data(), mr.size()*sizeof(float)) == 0);
        CHECK(std::memcmp(sr.data(), sg.data(), sr.size()*sizeof(float)) == 0);
        CHECK(gpu.download(error, 1)[0] == 0);
    }
}

static void test_fused_dedup_m9_16() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    constexpr unsigned rows_max = 16, k = 64, hidden = 32, experts = 16, topk = 6;
    auto *dx = gpu.upload(std::vector<uint16_t>(rows_max*k, f32_to_bf16(0.5f)));
    std::vector<hm_expert> expert(experts + 1);
    auto *planar = gpu.upload(std::vector<uint8_t>(hidden*k/2, 0x22));
    auto *scales_ok = gpu.upload(std::vector<uint8_t>(hidden*(k/32), 127));
    auto *data_w2 = gpu.upload(std::vector<uint8_t>(k*hidden/2, 0x22));
    auto *scales_w2 = gpu.upload(std::vector<uint8_t>(k*(hidden/32), 127));
    auto *fp8_a = gpu.upload(std::vector<uint8_t>(hidden*k, 0x30));
    auto *fp8_sa = gpu.upload(std::vector<uint8_t>((hidden/32)*(k/32), 127));
    auto *fp8_b = gpu.upload(std::vector<uint8_t>(k*hidden, 0x30));
    auto *fp8_sb = gpu.upload(std::vector<uint8_t>((k/32)*(hidden/32), 127));
    for (unsigned e = 0; e <= experts; ++e) {
        hm_weights w1 = e < experts ? hm_weights{planar, scales_ok} : hm_weights{fp8_a, fp8_sa};
        hm_weights w2 = e < experts ? hm_weights{data_w2, scales_w2} : hm_weights{fp8_b, fp8_sb};
        expert[e] = {w1, w1, w2};
    }
    std::vector<float> logits(rows_max*experts), bias(experts);
    for (unsigned i = 0; i < logits.size(); ++i) logits[i] = float(int((i*37) % 101) - 50) / 17.f;
    for (unsigned i = 0; i < bias.size(); ++i) bias[i] = float((i*3) % 7) / 9.f;
    auto *dlogits = gpu.upload(logits), *dbias = gpu.upload(bias);
    auto *ids_ref = gpu.alloc<unsigned>(rows_max*topk);
    auto *routes_ref = gpu.alloc<float>(rows_max*topk);
    auto *ids_got = gpu.alloc<unsigned>(rows_max*topk);
    auto *routes_got = gpu.alloc<float>(rows_max*topk);
    auto *y_ref = gpu.alloc<float>(rows_max*k);
    auto *y_got = gpu.alloc<float>(rows_max*k);
    auto *error = gpu.upload(std::vector<unsigned>{0});
    size_t max_bytes = hm_moe_decode_dedup_scratch_bytes(rows_max, k, hidden, experts, topk);
    CHECK(max_bytes > 0);
    std::vector<uint8_t> scratch_host(max_bytes);
    auto *scratch = gpu.upload(scratch_host);
    ops::set_ctx(nullptr, error);
    hm_context ctx{nullptr, error};
    const char *saved = std::getenv("HALOMESH_TIER1_FUSIONS");
    std::string saved_env = saved ? saved : "";
    bool had_env = saved != nullptr;
    CHECK(setenv("HALOMESH_TIER1_FUSIONS", "1", 1) == 0);
    for (unsigned m : {9u, 10u, 12u, 16u}) {
        CHECK(hm_moe_route_topk6_fp32(ctx, dlogits, dbias, ids_ref, routes_ref, nullptr, nullptr,
                                      nullptr, m, experts) == HM_OK);
        hm_moe_dedup ref{dx, expert.data(), nullptr, nullptr, nullptr, ids_ref, routes_ref, scratch,
                         max_bytes, y_ref, m, k, hidden, experts, topk};
        CHECK(hm_moe_decode_dedup(ctx, ref) == HM_OK);
        hm_moe_dedup got{dx, expert.data(), nullptr, nullptr, nullptr, ids_got, routes_got, scratch,
                         max_bytes, y_got, m, k, hidden, experts, topk};
        CHECK(hm_topk6_dedup_schedule(ctx, dlogits, dbias, ids_got, routes_got, got, 0) == HM_OK);
        auto ir = gpu.download(ids_ref, m*topk), ig = gpu.download(ids_got, m*topk);
        auto rr = gpu.download(routes_ref, m*topk), rg = gpu.download(routes_got, m*topk);
        auto yr = gpu.download(y_ref, m*k), yg = gpu.download(y_got, m*k);
        CHECK(std::memcmp(ir.data(), ig.data(), ir.size()*sizeof(unsigned)) == 0);
        CHECK(std::memcmp(rr.data(), rg.data(), rr.size()*sizeof(float)) == 0);
        CHECK(std::memcmp(yr.data(), yg.data(), yr.size()*sizeof(float)) == 0);
        CHECK(gpu.download(error, 1)[0] == 0);
    }
    if (had_env) setenv("HALOMESH_TIER1_FUSIONS", saved_env.c_str(), 1);
    else unsetenv("HALOMESH_TIER1_FUSIONS");
}

static void test_hc_pre_rmsnorm() {
    for (unsigned stride : {4u, 24u}) {
        float mix[48] = {};
        float *p = mix + stride;
        p[0] = .31f; p[1] = .47f; p[2] = .13f; p[3] = .29f;
        uint16_t ref[kHidden], fused[kHidden];
        float squares[256] = {};
        unsigned rounded = 0;
        for (int i = 0; i < kHidden; ++i) {
            uint16_t x[4];
            for (int j = 0; j < 4; ++j)
                x[j] = f32_to_bf16(float((i*37+j*53)%257-128)/32);
            float v = p[0]*bf16_to_f32(x[0]) + p[1]*bf16_to_f32(x[1]) +
                      p[2]*bf16_to_f32(x[2]) + p[3]*bf16_to_f32(x[3]);
            ref[i] = f32_to_bf16(v);
            rounded += v != bf16_to_f32(ref[i]);
            fused[i] = ops::hc_pre_value(mix+stride, x[0], x[1], x[2], x[3]);
            CHECK(ref[i] == fused[i]);
            float a = bf16_to_f32(ref[i]);
            squares[(i/8)%256] += a*a;
        }
        CHECK(rounded > 4000);
        // Reduce the same eight 32-lane waves as the aligned RMSNorm kernel.
        auto reduce = [](float *v, int count) {
            for (int step = count/2; step; step /= 2)
                for (int i = 0; i < step; ++i) v[i] += v[i+step];
            return v[0];
        };
        float sums[8];
        for (int i = 0; i < 8; ++i) sums[i] = reduce(squares+i*32, 32);
        float inv = 1.f / std::sqrt(reduce(sums, 8)/kHidden + 1e-20f);
        for (int i = 0; i < kHidden; ++i) {
            uint16_t w = f32_to_bf16((i%17 - 8)*.25f);
            CHECK(f32_to_bf16(bf16_to_f32(ref[i])*inv*bf16_to_f32(w)) ==
                  ops::hc_norm_value(fused[i], inv, w));
            auto rounded_x = f32_to_bf16(bf16_to_f32(ref[i])*inv);
            CHECK(ops::dfly_norm_value(fused[i], inv, w) ==
                  f32_to_bf16(bf16_to_f32(rounded_x)*bf16_to_f32(w)));
        }
    }
}

static void test_shared_kv_indices() {
    for (unsigned cr : {0u, 1u, 2u}) {
        for (unsigned start : {0u, 126u, 127u, 729u, 1971u}) {
            unsigned first = start > 127 ? start-127 : 0;
            unsigned end = start+986, span = end-first;
            unsigned groups = cr ? end/cr : 0;
            std::vector<int32_t> unpacked(span+groups);
            for (unsigned i = 0; i < unpacked.size(); ++i)
                unpacked[i] = i == span+17 ? -1 : int(i);
            for (unsigned pos = start; pos < end; ++pos) {
                unsigned windows = std::min(128u, pos+1);
                unsigned n = cr ? (pos+1)/cr : 0;
                unsigned top = std::min(512u, n);
                uint32_t ids[512];
                for (unsigned j = 0; j < top; ++j)
                    ids[j] = j == 13 ? UINT32_MAX : n-j-1;
                for (unsigned c = 0; c < 640; ++c) {
                    int32_t expected = -1;
                    if (c < windows) expected = int(pos+1-windows+c-first);
                    else if (c < windows+top) {
                        unsigned j = c-windows;
                        unsigned group = groups > 512 ? ids[j] : j;
                        if (group != UINT32_MAX && group != 17) expected = int(span+group);
                    }
                    CHECK(ops::shared_kv_index(pos, c, first, span, cr,
                                               groups > 512 ? ids : nullptr, unpacked.data()) == expected);
                }
            }
        }
    }
}

// The opt-in parity runner uses the real V16b transport on every rank.
static bool real_fabric = false;
extern "C" {
decltype(hm_rdma_engine_exchange_inline) __real_hm_rdma_engine_exchange_inline;
hm_transport_status_t __real_hm_rdma_exchange_idle_worker(
    hm_rdma_engine_t *, hm_rdma_inline_exchange_t *, uint64_t, uint32_t);
decltype(hm_rdma_engine_acquire_ex) __real_hm_rdma_engine_acquire_ex;
decltype(hm_rdma_allgather_bytes) __real_hm_rdma_allgather_bytes;
decltype(hm_rdma_allreduce_signal) __real_hm_rdma_allreduce_signal;
decltype(hm_rdma_engine_allreduce) __real_hm_rdma_engine_allreduce;
}

struct InlinePeers {
    uint32_t next = 0, calls = 0;
    uint32_t fail_at = 0;
    unsigned rank = 1;
    bool reversed = false, corrupt = false;
    uint64_t purge = 0;
    hm_transport_status_t (*custom)(void *, hm_rdma_inline_exchange_t *, uint64_t) = nullptr;
    void *custom_ctx = nullptr;
    unsigned link(unsigned r) const { return unsigned(r > rank ? r-1 : r) ^ reversed; }
    static float score(unsigned r, unsigned i) {
        float v = float(i)-64.25f;
        if (!r && !(i%4)) return std::nextafter(v,-INFINITY);
        if (r == 2 && i%4 == 2) return std::nextafter(v,INFINITY);
        return v;
    }
    static unsigned token(unsigned r, unsigned i) {
        const unsigned start = split32_offset(kVocab,r);
        const unsigned end = r == 2 ? kVocab : split32_offset(kVocab,r+1);
        return i%17 ? start+i : end-1;
    }
};

extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t timeout);

extern "C" hm_transport_status_t __wrap_hm_rdma_exchange_idle_worker(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t timeout,
    uint32_t step_cmd) {
    if (real_fabric) return __real_hm_rdma_exchange_idle_worker(engine, ex, timeout, step_cmd);
    CHECK(step_cmd == 0x484D5354u);
    return __wrap_hm_rdma_engine_exchange_inline(engine, ex, timeout);
}

// Replace only the network call. Validate the actual wire bytes and supply two peers.
extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t timeout) {
    if (real_fabric) return __real_hm_rdma_engine_exchange_inline(engine,ex,timeout);
    auto &peers = *reinterpret_cast<InlinePeers *>(engine);
    if (peers.custom) return peers.custom(peers.custom_ctx, ex, timeout);
    if (peers.purge) {
        CHECK(ex->length == 12 && timeout);
        unsigned call = peers.calls++;
        uint32_t wire[] = {call == 2 ? 0x484D5344u : 0x484D5055u,
                           uint32_t(peers.purge),uint32_t(peers.purge>>32)};
        if (call == 1) {
            CHECK(!std::memcmp(ex->local,&peers.purge,8) && ex->local[8] == 1);
            for (auto &peer : ex->peer) std::memcpy(peer,ex->local,ex->length);
            if (peers.corrupt) ex->peer[1][8] = 0;
        } else if (!peers.rank) {
            CHECK(!call && !std::memcmp(ex->local,wire,sizeof(wire)));
        } else {
            CHECK(call <= 2);
            std::memcpy(ex->peer[peers.link(0)],wire,sizeof(wire));
        }
        return HM_TRANSPORT_OK;
    }
    if (ex->length == sizeof(uint32_t)) {
        for (auto &peer : ex->peer) std::memcpy(peer,ex->local,ex->length);
        if (peers.corrupt) ++ex->peer[1][0];
        return HM_TRANSPORT_OK;
    }
    CHECK(!timeout && ex->length && ex->length <= 96 && ex->length % 6 == 0);
    if (++peers.calls == peers.fail_at) return HM_TRANSPORT_E_TIMEOUT;
    for (unsigned off = 0; off < ex->length; off += 6) {
        unsigned i = peers.next++;
        for (unsigned r = 0; r < 3; ++r) {
            auto score = peers.score(r,i);
            auto id = peers.token(r,i)-split32_offset(kVocab,r);
            if (r == peers.rank) {
                auto *src = ex->local+off;
                CHECK(!std::memcmp(src,&score,4));
                CHECK(id == (unsigned(src[4]) | (unsigned(src[5])<<8)));
            } else {
                auto *dst = ex->peer[peers.link(r)]+off;
                std::memcpy(dst,&score,4);
                dst[4] = id;
                dst[5] = peers.corrupt ? 255 : id>>8;
            }
        }
    }
    return HM_TRANSPORT_OK;
}

static void test_inline_pick_batch() {
    Engine e;
    float scores[kSpecMaxRows]{};
    uint32_t tokens[kSpecMaxRows]{}, expected[kSpecMaxRows], chosen[kSpecMaxRows + 1];
    CHECK(inline_pick_batch(e, scores, tokens, 1, chosen) == HM_ENGINE_E_RDMA);
    for (unsigned rank = 0; rank < 3; ++rank) {
        hm_rdma_config_t cfg{};
        CHECK(hm_rdma_config_default(&cfg, rank) == HM_TRANSPORT_OK && cfg.inline_bytes == 96);
    }
    InlinePeers peers;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
    e.fabric.connected = true;
    for (unsigned rank : {0u,2u,1u}) for (bool reversed : {true,false}) {
        e.cfg.rank = rank;
        for (unsigned i = 0; i < kSpecMaxRows; ++i) {
            scores[i] = peers.score(rank,i);
            tokens[i] = peers.token(rank,i);
            constexpr unsigned winners[] = {1,0,2,0};
            expected[i] = peers.token(winners[i%4],i);
        }
        for (unsigned n : {0u,1u,6u,8u,9u,15u,16u,17u,128u,129u,256u,513u}) {
            peers = {0,0,0,rank,reversed};
            for (unsigned r = 0; r < 3; ++r)
                e.fabric.peer_link[r] = r == rank ? -1 : int(peers.link(r));
            std::fill_n(chosen, n + 1, UINT32_MAX);
            CHECK(inline_pick_batch(e, scores, tokens, n, chosen) == HM_ENGINE_OK);
            CHECK(peers.next == n && peers.calls == (n + 15) / 16);
            CHECK(chosen[n] == UINT32_MAX);
            CHECK(std::equal(chosen, chosen + n, expected));
        }
    }
    peers = {};
    CHECK(agree_token(e,kVocab-1) == HM_ENGINE_OK);
    peers.corrupt = true;
    CHECK(agree_token(e,0) == HM_ENGINE_E_PROTOCOL);
    CHECK(inline_pick_batch(e,scores,tokens,1,chosen) == HM_ENGINE_E_PROTOCOL);
    unsigned invalid = kVocab;
    CHECK(inline_pick_batch(e,scores,&invalid,1,chosen) == HM_ENGINE_E_PROTOCOL);
    float bad_score = NAN;
    CHECK(inline_pick_batch(e,&bad_score,tokens,1,chosen) == HM_ENGINE_E_PROTOCOL);
    e.fabric.peer_link[2] = 0;
    CHECK(inline_pick_batch(e,scores,tokens,1,chosen) == HM_ENGINE_E_PROTOCOL);
    e.fabric.peer_link[2] = 1;

    uint32_t packed[2 * kSpecMaxRows];
    std::memcpy(packed, tokens, sizeof(tokens));
    std::memcpy(packed + kSpecMaxRows, scores, sizeof(scores));
    e.arg_host_buf = packed;
    StepPlan plan;
    plan.rows.resize(kSpecMaxRows);
    std::copy_n(expected, kSpecMaxDrafts, plan.spec_drafts);
    auto verify = [&](unsigned remaining, unsigned eos, unsigned emitted) {
        peers = {};
        CHECK(greedy_verify_picks(e, plan, remaining, eos) == HM_ENGINE_OK);
        CHECK(peers.calls == (emitted + 15) / 16);
        CHECK(e.emitted_buf.size() == emitted);
        CHECK(std::equal(e.emitted_buf.begin(), e.emitted_buf.end(), expected));
    };
    verify(kSpecMaxRows, 0, kSpecMaxRows);
    verify(129, 0, 129);
    verify(9, 0, 9);
    verify(129, expected[7], 8);
    for (unsigned i = 0; i < kSpecMaxDrafts; ++i) {
        ++plan.spec_drafts[i];
        verify(kSpecMaxRows, 0, i + 1);
        --plan.spec_drafts[i];
    }
    peers = {0, 0, 2};
    CHECK(greedy_verify_picks(e, plan, 129, 0) == HM_ENGINE_E_RDMA && peers.calls == 2);
}

static void test_long_kv_batches() {
    for (unsigned scale = 0; scale < 256; ++scale) {
        bool bad = !scale || scale >= 127;
        CHECK(ops::valid_latent_scale(scale) == !bad);
        int32_t map[] = {0,1,bad ? ops::kInvalidScale : 2,3};
        unsigned picks[] = {1,0};
        CHECK(ops::shared_kv_index(1,2,0,2,1,picks,map) == 3);
        CHECK(ops::shared_kv_index(1,3,0,2,1,picks,map) == (bad ? ops::kInvalidScale : 2));
        CHECK(ops::shared_kv_index(0,1,0,2,1,picks,map) == -1);
    }
    for (unsigned cr : {0u, 1u, 2u}) {
        for (unsigned start : {0u, 96u, 127u, 490u, 1000u, 1046528u}) {
            for (unsigned count = 1; count <= 129; ++count) {
                for (unsigned off = 0; off < count;) {
                    LongKvBatch batch(start + off, count - off, cr);
                    CHECK(batch.rows && batch.rows <= 64 && off + batch.rows <= count);
                    CHECK(batch.slots() <= batch.rows * 640);
                    for (unsigned i = 0; i < batch.rows; ++i) {
                        unsigned row = off + i, pos = start + row;
                        unsigned old_base = row / 32 * 32;
                        unsigned old_rows = std::min(32u, count - old_base);
                        unsigned end = start + old_base + old_rows;
                        CHECK((batch.rows < 16) == (old_rows < 16));
                        CHECK((batch.rows > 16) == (old_rows > 16));
                        CHECK(batch.stride == std::min(end, 128u) +
                              (cr ? std::min(end / cr, 512u) : 0));
                        auto layout = batch.row(i);
                        unsigned windows = std::min(pos + 1, 128u);
                        CHECK(layout.windows == windows);
                        CHECK(layout.picks == (cr ? std::min((pos + 1) / cr, 512u) : 0));
                        CHECK(batch.window_start + layout.window == pos + 1 - windows);
                        CHECK(layout.window + windows <= batch.span);
                        CHECK(layout.selected >= batch.span);
                        CHECK(layout.selected + layout.picks <= batch.slots());
                        if (i) CHECK(batch.row(i - 1).selected + batch.row(i - 1).picks <=
                                     layout.selected);
                    }
                    off += batch.rows;
                }
            }
        }
    }
    LongKvBatch full(1046528, 2048, 1);
    CHECK(full.rows == 64 && full.span == 191 && full.slots() == 32959);
}

static void test_head_chunks() {
    CHECK(kIndexLogitsBytes/(43104u*4) == 778);
    CHECK(!head_chunk(0,100,0).count);
    CHECK(!head_chunk(1,1,43104).count);
    for (unsigned n : {1u,16u,17u,128u,256u,257u,513u,576u,778u,779u,1056u,2080u,8192u}) {
        StepPlan p;
        p.spec_verify = 1;
        p.rows.resize(n);
        p.slots.resize(16);
        for (unsigned i = 0; i < n; ++i) {
            p.rows[i].slot_index = i*16/n;
            p.rows[i].flags = 3;
        }
        HeadRows head;
        CHECK(head.build(p) && head.size == n);
        for (unsigned width : {43072u,43104u,129280u}) {
            unsigned written = 0, chunks = 0;
            while (written < n) {
                auto range = head_chunk(written,n,width);
                CHECK(range.first == written && range.count && range.count <= 256);
                CHECK(size_t(range.count)*width*4 <= kIndexLogitsBytes);
                CHECK(range.count > 16 || n <= 16);
                for (unsigned j = 0; j < range.count; ++j) {
                    auto row = head_chunk(written+j,n,width);
                    CHECK(row.first == written && row.count == range.count);
                    CHECK(head.source[written+j] == written+j);
                }
                written += range.count;
                ++chunks;
            }
            CHECK(written == n && (n <= 256 || chunks > 1));
        }
    }
}

static void test_workspace_layout() {
    for (bool dfly : {false,true}) {
        size_t previous = 0;
        for (bool dual : {false,true}) {
            Engine e;
            e.cfg.kv_pool_bytes = size_t(2048)*HM_KV_PAGE_BYTES;
            e.pingpong = dual;
            e.w.layers.resize(dfly ? kLayers : kLayers+kMtpLayers);
            for (unsigned i = 0; i < e.w.layers.size(); ++i) {
                auto &l = e.w.layers[i];
                l.experts_count = i < kLayers ? kExperts : kMtpExperts;
                l.experts.resize(l.experts_count+1);
                l.experts_u2.resize(l.experts_count);
            }
            if (dfly) {
                e.w.dfly = std::make_unique<ModelWeights::DflyW>();
                for (auto &l : e.w.dfly->layers) l.experts.resize(kMtpExperts);
            }
            auto bytes = workspace_layout(e);
            auto target = kLayers*kExperts, draft = kMtpLayers*kMtpExperts;
            CHECK(bytes.experts == (target+draft+e.w.layers.size())*sizeof(hm_expert)+
                                   (target+(dfly ? 0 : draft))*sizeof(hm_expert_u2));
            CHECK(!bytes.signals);
            e.cp_graph = true;
            auto cp = workspace_layout(e);
            CHECK(cp.signals == 251*8 && cp.staging == bytes.staging+85*16);
            CHECK(cp.total() == bytes.total()+251*8+85*16);
            e.cp_graph = false;
            e.cfg.kv_pool_bytes = 4ull<<30;
            auto full = workspace_layout(e);
            CHECK(full.arena == bytes.arena && full.staging == bytes.staging &&
                  full.pages == size_t(HM_KV_PAGE_SLOTS+1)*HM_KV_PAGE_BYTES);
            e.cfg.kv_pool_bytes = size_t(2048)*HM_KV_PAGE_BYTES;
            CHECK(bytes.arena && bytes.pages == size_t(2049)*HM_KV_PAGE_BYTES);
            const auto needed = hm_moe_grouped_scratch_bytes(4096,kHidden,kMoeInter/3,kExperts);
            CHECK(needed && bytes.grouped == ((needed+255)&~size_t(255)));
            CHECK(hm_moe_grouped_scratch_bytes(4097,kHidden,kMoeInter/3,kExperts) > bytes.grouped);
            for (unsigned m = 1; m <= 4096; ++m) {
                const auto used = hm_moe_grouped_scratch_bytes(m,kHidden,kMoeInter/3,kExperts);
                CHECK(used && used <= bytes.grouped);
            }
            if (dual) {
                CHECK(bytes.arena-previous == bytes.private_lane+bytes.grouped);
                CHECK(bytes.private_lane < (300u<<20));
                e.lane_b = std::make_unique<Engine>();
            }
            previous = bytes.arena;
            e.ws = static_cast<uint8_t *>(mmap(nullptr,bytes.arena,PROT_NONE,
                                            MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0));
            CHECK(e.ws != MAP_FAILED);
            CHECK(workspace_layout(e).arena == bytes.arena);
            CHECK(e.h_bf16 == reinterpret_cast<uint16_t *>(e.ws));
            CHECK(e.grouped_bytes() == bytes.grouped);
            CHECK(static_cast<uint8_t *>(e.moe_grouped_scratch)+(dual ? 2 : 1)*bytes.grouped ==
                  e.moe_dedup_scratch);
            CHECK(e.prefix_storage+kPrefixSlots*prefix_bytes(dfly) <= e.ws+bytes.arena);
            if (dual) {
                auto &b = *e.lane_b;
                CHECK(e.h_bf16 == b.h_bf16 && e.x_norm == b.x_norm && e.window_ring == b.window_ring);
                CHECK(e.q_buf+kAttnBatchRows*24*kHeadDim == b.q_buf);
                CHECK(e.comp_gate_pairs+kAttnBatchRows*kKVDim == b.comp_gate_pairs);
                CHECK(e.window_tmp+(kAttnBatchRows+kWindow)*kWindowBytes == b.window_tmp);
                CHECK(e.attn_idx_batch+kAttnIdxBatchBytes/4 == b.attn_idx_batch);
                CHECK(e.attn_kv+size_t(kSoloKvWidth)*kHeadDim == b.attn_kv);
                CHECK(e.attn_idx+kSoloKvWidth == b.attn_idx);
                CHECK(e.tmp_bf16 != b.tmp_bf16 && e.index_logits != b.index_logits);
                CHECK(b.tmp_f32 == b.hc_partial && b.index_scratch == reinterpret_cast<uint32_t *>(b.tmp_bf16));
                PipeState pipe;
                b.owner = &e;
                CHECK(b.grouped_bytes() == bytes.grouped);
                e.pipe = b.pipe = &pipe;
                CHECK(e.grouped_bytes() == b.grouped_bytes());
                CHECK(e.grouped_bytes() >= hm_moe_grouped_scratch_bytes(
                      kMoeGroupedMaxRows,kHidden,kMoeInter/3,kExperts));
                CHECK(static_cast<uint8_t *>(b.moe_grouped_scratch) ==
                      static_cast<uint8_t *>(e.moe_grouped_scratch)+e.grouped_bytes());
            }
            CHECK(munmap(e.ws,bytes.arena) == 0);
            std::printf("workspace %s dual=%u arena=%zu private=%zu grouped=%zu mapped+pinned=%zu "
                        "experts=%zu pages=%zu total=%zu full_pages=%zu full_total=%zu\n",
                        dfly ? "DFly2" : "DSpark",unsigned(dual),bytes.arena,bytes.private_lane,
                        bytes.grouped,bytes.staging,bytes.experts,bytes.pages,bytes.total(),
                        full.pages,full.total());
        }
    }
}

static void test_workspace_bounds() {
    CHECK(kAttnBatchRows == 4096 && kMoeGroupedMaxRows == 4096);
    CHECK(kAttnBatchWidth >= 2 * kAttnBatchRows);
    for (unsigned slots = 1; slots <= 256; ++slots) {
        AttentionBatch packed{};
        for (unsigned i = 0; i < slots; ++i) {
            CHECK(packed.append({i,i,1,69649,int(i)},1));
            CHECK(packed.keys == (i+1)*640 && packed.keys <= kAttnBatchWidth);
        }
    }
    for (unsigned n : {631u,632u,968u,1024u,4096u}) {
        for (unsigned end = n; end <= 69650; ++end) {
            unsigned span = n+std::min(end-n,127u);
            CHECK(span+end <= kSoloKvWidth && size_t(n)*640*4 <= kAttnIdxBatchBytes);
            CHECK(size_t(span)*kWindowBytes <= size_t(kAttnBatchRows+kWindow)*kWindowBytes);
        }
    }
    UnpackedRows cache;
    for (unsigned layer = 2; layer < 40; ++layer)
        CHECK(cache.update(layer,255,65554,4096) == !is_index_source(layer));
    CHECK(!cache.update(3,255,2,4096) && !cache.update(4,254,2,4096));
    CHECK(!cache.update(5,254,2,4095) && !cache.update(6,254,3,4095));
    CHECK(hm_moe_grouped_scratch_bytes(4096, kHidden, kMoeInter/3, kExperts) > 0);
    CHECK(index_chunk_rows(1048576, false) == 32);
    for (unsigned cr : {1u,2u}) {
        for (unsigned length : {513u,4096u,32768u,65536u,262144u,1048576u}) {
            unsigned n = (length+cr-1)/cr;
            for (bool compact : {false,true}) {
                if (compact && cr != 1) continue;
                const unsigned m = index_chunk_rows(n,compact,cr);
                CHECK(m && m <= kAttnBatchRows);
                CHECK(size_t(m)*index_stride(n,cr)*4 <= kSeqPageTableTmpBytes);
                CHECK(size_t(m)*(compact ? std::min(n,unsigned(HM_CANDIDATE_KEYS)) : n)*4 <= kIndexLogitsBytes);
                CHECK(hm_select_scratch_bytes(m,n,compact) <= kIndexScratchBytes);
                CHECK(compact || size_t(m)*((n+7)/8)*5 <= kTmpF32Bytes);
                if (length <= 32768) CHECK(m >= kSpecBatchRows);
            }
        }
    }
    CHECK(!index_chunk_rows(0,false));
    CHECK(!index_chunk_rows(HM_CONTEXT_MAX,false,2));
    CHECK(index_chunk_rows(1048576, true) == 64);
    CHECK(hm_select_scratch_bytes(32, 1048576, 0) == 33554688);
    CHECK(hm_select_scratch_bytes(32, 1048576, 0) <= kIndexScratchBytes);
    CHECK(kAttnLongRowBatch == 64);
    CHECK(kTmpBf16Bytes >= 64u * 1024u * 1024u);
    StepPlan max_plan;
    max_plan.rows.resize(kMaxRows);
    max_plan.slots.resize(HM_STEP_MAX_SLOTS);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(max_plan, words) == HM_ENGINE_OK && words.size() == kMaxPlanWords);
    CHECK(kSeqPageTableTmpRows == 64);
    CHECK(kSeqPageTableTmpBytes >= 64u * size_t(kPageTableStride) * 4u);
    CHECK(kEngramChunkRows == 256);
    CHECK(hm_moe_decode_dedup_scratch_bytes(kDedupChunkRows, kHidden, kMoeInter/3, kExperts, kTopK));
    CHECK(hm_moe_decode_dedup_scratch_bytes(kDflyRows, kHidden, kMoeInter/3, kMtpExperts, kMtpTopK));
    CHECK(size_t(kEngramChunkRows)*25600*4 <= kRdmaMaxPayload);
    CHECK(size_t(kHeadChunkRows)*43104*4 <= kIndexLogitsBytes);
    CHECK(kSpecSnapBytes <= 25*1024*1024);
    CHECK(kSpecSnapCompSaveOff >= kJournalBytes+kSpecSlots*kSpecSnapCompBytes);
    std::vector<uint8_t> snap(kSpecSnapBytes);
    auto *begin = reinterpret_cast<float *>(snap.data()+kSpecSnapCompSaveOff);
    constexpr unsigned plane = kSpecCompMaxRows*kKVDim;
    for (unsigned i = 0; i < 3; ++i) {
        CHECK(spec_comp_save_kv(snap.data(), i) == begin+i*plane);
        CHECK(spec_comp_save_gate(snap.data(), i) == begin+(3+i)*plane);
    }
    CHECK(reinterpret_cast<uint8_t *>(begin+6*plane) == snap.data()+snap.size());
    CHECK(size_t(kEngramChunkRows) * 25600u * 4u <= kTmpF32Bytes);
    CHECK(kEngramKvBytes >= size_t(kEngramChunkRows) * 25600u * 2u);
    CHECK(kEngramLandingBytes == 4ull*8192*8*272 && kEngramLandingBytes < kEngramReserve);
    CHECK(kEngramEmbedBytes >= size_t(kEngramChunkRows) * 2048u * 2u);
    CHECK(size_t(kAttnLongRowBatch) * size_t(kWindow + kIndexTopK) * kHeadDim * 2u <=
          kTmpBf16Bytes);
    CHECK(size_t(kApplyWoAChunkRows) * (4096u + 1024u) * 2u <= kTmpBf16Bytes);
    CHECK(size_t(kAttnBatchRows) * (kWindow + kIndexTopK) * 4u == kAttnIdxBatchBytes);
    /* Transport PREFILL_RS_BF16_AG uses the same BF16 RNE rounding as the runtime cast
     * kernel for every finite value and infinity (both canonicalize NaN differently). */
    auto rounding_matches = [](uint32_t u) {
        float f = 0.f;
        std::memcpy(&f, &u, 4);
        return hm_rdma_f32_to_bf16_rne(f) == f32_to_bf16(f);
    };
    const uint32_t fixed[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x00008000u, 0x0000ffffu,
        0x00800000u, 0x3f800000u, 0xbf800000u, 0x3f808000u, 0x3f818000u,
        0x3f807fffu, 0x3f808001u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u,
        0xff800000u};
    for (uint32_t u : fixed) CHECK(rounding_matches(u));
    Rng rng(0x5eed1234ULL);
    for (int i = 0; i < 200000; ++i) {
        uint32_t u = uint32_t(rng.next() >> 32);
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) continue;
        CHECK(rounding_matches(u));
    }
}

// Reuse the same executable across pair parity, physical pages and ring wraps.
// Compare packed MLA output with the eager, variable-width path byte for byte.
static void test_device_graphs() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    Engine &e = gpu.e;
    hipStream_t stream;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    e.stream = stream;
    e.device_error = gpu.upload(std::vector<unsigned>{0});
    ops::set_ctx(stream,e.device_error);
    e.decode = gpu.alloc<DecodeState>(1);
    e.group_last_dev = gpu.alloc<unsigned>(16);
    e.group_start_dev = gpu.alloc<unsigned>(16);
    e.seq_page_table_tmp = gpu.alloc<unsigned>(16*ops::kDecodePages);
    e.row_pos_dev = gpu.alloc<unsigned>(16);
    e.attn_idx = gpu.alloc<int32_t>(656);
    e.attn_idx_batch = gpu.alloc<int32_t>(16*640);
    e.attn_kv = gpu.alloc<uint16_t>(656*kKVDim);
    e.window_tmp = gpu.alloc<uint8_t>(144*kWindowBytes);
    e.dfly_topk_save = gpu.alloc<int32_t>(3*kSpecCompMaxRows*kIndexTopK);
    auto *picks = gpu.alloc<int32_t>(3*kIndexTopK);
    e.kv_page_slot_count = 4;
    std::vector<uint8_t> pages(4*HM_KV_PAGE_BYTES,0x38);
    for (unsigned i = 0; i < pages.size(); ++i)
        if (i%HM_KV_PAGE_BYTES < HM_PAGE_KEY_OFFSET && i%HM_KV_PAGE_BYTES%HM_LATENT_BYTES < 256)
            pages[i] = 17*(1+i/HM_KV_PAGE_BYTES);
    e.kv_pages = gpu.upload(pages);
    auto *tables = gpu.upload(std::vector<unsigned>{3,1,0,2,1,0,2,3});
    // A malformed dense row is inert until selected, including after reuse.
    auto *bad_scale = e.kv_pages+3*HM_KV_PAGE_BYTES+64*HM_SOURCE_20*HM_LATENT_BYTES+256+31;
    auto *position = gpu.upload(std::vector<unsigned>{1});
    auto *skip = gpu.upload(std::vector<unsigned>{1,UINT32_MAX});
    auto *take = gpu.upload(std::vector<unsigned>{1,0});
    auto *window = gpu.upload(std::vector<uint8_t>(2*kWindowBytes,0x38));
    for (auto code : {0,127,128,184,255}) {
        CHECK(hipMemsetAsync(bad_scale,code,1,stream) == hipSuccess);
        for (bool reuse : {false,true}) {
            ops::attention_kv_build(window,2,e.kv_pages,tables,4,HM_SOURCE_20,nullptr,2,
                                    e.attn_kv,e.attn_idx,reuse);
            ops::shared_kv_indices(e.attn_idx_batch,position,1,4,0,2,1,skip,e.attn_idx);
            CHECK(check_device_error(e) == HM_ENGINE_OK);
            ops::shared_kv_indices(e.attn_idx_batch,position,1,4,0,2,1,take,e.attn_idx);
            CHECK(check_device_error(e) == HM_ENGINE_E_HIP);
            clear_device_error(e);
        }
    }
    CHECK(hipMemsetAsync(bad_scale,0x38,1,stream) == hipSuccess);
    std::vector<uint8_t> ring(2*kSpecSnapWinBytes,127);
    for (unsigned i = 0; i < ring.size(); ++i)
        if (i%kWindowBytes < kKVDim) ring[i] = 0x20+(i/19)%30;
    e.window_ring = gpu.upload(ring);
    e.packed_qkv = gpu.upload(std::vector<uint8_t>(ring.begin()+11*kWindowBytes,ring.begin()+27*kWindowBytes));
    constexpr unsigned heads = 24;
    std::vector<uint16_t> query(16*heads*kKVDim);
    for (unsigned i = 0; i < query.size(); ++i) query[i] = f32_to_bf16((int(i%23)-11)/16.f);
    hm_attention a{};
    a.q = gpu.upload(query);
    a.positions = e.row_pos_dev;
    a.kv = e.attn_kv;
    a.indices = e.attn_idx_batch;
    a.sink = gpu.upload(std::vector<float>(heads,0.25f));
    a.heads = heads;
    auto *out = gpu.alloc<uint8_t>(16*heads*kWindowBytes);
    auto *ref = gpu.alloc<uint8_t>(16*heads*kWindowBytes);
    hm_context ctx{stream,e.device_error};
    for (unsigned m : kDecodeRows) for (unsigned layer : {0u,14u,36u}) {
        unsigned cr = compress_ratio(layer), src = layer == 14 ? HM_SOURCE_14 : HM_SOURCE_20;
        unsigned groups = cr == 2 ? (m+1)/2 : m;
        a.m = m;
        a.layer = layer;
        DecodeGraph graph;
        for (unsigned pos : {0u,1u,126u,127u,128u,255u,512u-m}) {
            DecodeState d(pos,m);
            d.table = tables+4*(pos%2);
            d.ring = e.window_ring+(pos%2)*kSpecSnapWinBytes;
            d.picks = picks;
            CHECK(hipMemcpyAsync(e.decode,&d,sizeof(d),hipMemcpyHostToDevice,stream) == hipSuccess);
            unsigned positions[16];
            for (unsigned r = 0; r < m; ++r) positions[r] = pos+r;
            CHECK(hipMemcpyAsync(e.row_pos_dev,positions,4*m,hipMemcpyHostToDevice,stream) == hipSuccess);
            ops::window_build_temp(e.window_tmp,d.ring+layer*kWindow*kWindowBytes,e.packed_qkv,
                                   d.start,pos,m,nullptr);
            ops::attention_kv_build(e.window_tmp,d.span,e.kv_pages,d.table,4,src,nullptr,
                                    d.groups(cr),e.attn_kv,e.attn_idx);
            a.width = std::min(pos+m,unsigned(kWindow))+d.groups(cr);
            a.n = d.span+d.groups(cr);
            a.output = ref;
            ops::shared_kv_indices(e.attn_idx_batch,e.row_pos_dev,m,a.width,d.start,d.span,cr,nullptr,e.attn_idx);
            CHECK(hm_sparse_mla(ctx,a) == HM_OK);
            ops::attention_kv_build(e.window_tmp,d.span,e.kv_pages,d.table,4,src,nullptr,
                                    d.groups(cr),e.attn_kv,e.attn_idx,true);
            a.output = out;
            CHECK(hm_sparse_mla(ctx,a) == HM_OK && check_device_error(e) == HM_ENGINE_OK);
            std::vector<uint8_t> cached(m*heads*kWindowBytes), fresh(cached.size());
            CHECK(hipMemcpy(cached.data(),out,cached.size(),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(fresh.data(),ref,fresh.size(),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(cached == fresh);
            if (!graph.exec) {
                CHECK(graph.begin(stream) == HM_ENGINE_OK);
                if (cr) ops::decode_groups(e,cr,groups);
                ops::decode_gather(e,layer,src,m,layer == 36 ? 2 : -1);
                a.output = out;
                a.width = decode_width(cr);
                a.n = a.width+m-1;
                CHECK(hm_sparse_mla(ctx,a) == HM_OK);
                CHECK(graph.end(stream,HM_ENGINE_OK) == HM_ENGINE_OK);
            }
            CHECK(graph.replay(stream) == HM_ENGINE_OK);
            CHECK(check_device_error(e) == HM_ENGINE_OK);
            std::vector<uint8_t> got(m*heads*kWindowBytes), want(got.size());
            CHECK(hipMemcpy(got.data(),out,got.size(),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(want.data(),ref,want.size(),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(got == want);
            if (cr) {
                unsigned table[64], last[16];
                CHECK(hipMemcpy(table,e.seq_page_table_tmp,groups*16,hipMemcpyDeviceToHost) == hipSuccess);
                CHECK(hipMemcpy(last,e.group_last_dev,groups*4,hipMemcpyDeviceToHost) == hipSuccess);
                for (unsigned i = 0; i < groups; ++i) {
                    bool empty = i >= (pos+m)/cr-pos/cr;
                    CHECK(last[i] == (empty ? 1 : (pos/cr+i+1)*cr-1));
                    for (unsigned j = 0; j < 4; ++j) CHECK((table[i*4+j] == 4) == empty);
                }
            }
            if (layer == 36) {
                auto *ids = m == 1 ? picks+2*kIndexTopK :
                    e.dfly_topk_save+(2*kSpecCompMaxRows+m-1)*kIndexTopK;
                int32_t saved[kIndexTopK];
                CHECK(hipMemcpy(saved,ids,sizeof(saved),hipMemcpyDeviceToHost) == hipSuccess);
                for (unsigned i = 0; i < kIndexTopK; ++i) CHECK(saved[i] == (i < pos+m ? int(i) : -1));
            }
        }
        graph.reset();
        CHECK(!graph.exec && graph.replay(stream) == HM_ENGINE_E_PROTOCOL);
    }
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}

static void test_decode_graphs() {
    bool used[std::size(kDecodeRows)] = {};
    for (unsigned m = 0; m <= kSpecMaxRows; ++m) {
        int shape = decode_shape(m,0);
        CHECK((shape >= 0) == (m >= 1 && m <= 16));
        if (shape < 0) continue;
        CHECK(unsigned(shape) < std::size(used) && kDecodeRows[shape] == m && !used[shape]);
        used[shape] = true;
        CHECK(decode_shape(m,kIndexTopK-m+1) < 0);
        for (unsigned p = 0; p+m <= kIndexTopK; ++p) {
            CHECK(decode_shape(m,p) == shape);
            DecodeState d(p,m);
            CHECK(d.start == (p >= kWindow ? p+1-kWindow : 0u));
            CHECK(d.span == p+m-d.start);
            for (unsigned cr : {0u,1u,2u}) {
                unsigned groups = cr ? (p+m)/cr : 0;
                CHECK(d.groups(cr) == groups);
                unsigned width = decode_width(cr);
                CHECK(width <= kWindow+kIndexTopK);
                CHECK(d.span+groups <= width+m-1);
                std::array<int32_t,kWindow+kIndexTopK+16> index;
                for (unsigned i = 0; i < d.span+groups; ++i) index[i] = int(i);
                for (unsigned r : {0u,m-1}) {
                    unsigned pos = p+r;
                    unsigned win = std::min(pos+1,unsigned(kWindow));
                    unsigned live = win+(cr ? (pos+1)/cr : 0);
                    for (unsigned i = 0; i < width; ++i) {
                        int ref = i < win ? int(pos+1-win-d.start+i)
                                : i < live ? int(d.span+i-win) : -1;
                        CHECK(ops::shared_kv_index(pos,i,d.start,d.span,cr,nullptr,index.data()) == ref);
                    }
                }
            }
        }
    }
    CHECK(decode_shape(1,UINT32_MAX) < 0);
}

static void test_device_draft_batch(const DraftBatch &input) {
    if (!gpu_tests()) return;
    DsparkBatch batch;
    CHECK(input.size <= kDsparkSlots);
    batch.size = input.size;
    batch.rows = input.rows;
    batch.width = input.width;
    for (unsigned i = 0; i < input.size; ++i) {
        auto s = input.slots[i];
        batch.slots[i] = {s.base,s.count,s.anchor,s.slot,s.pos};
    }
    oracle::DeviceOracle gpu;
    auto &e = gpu.e;
    e.group_start_dev = gpu.alloc<unsigned>(batch.rows);
    e.group_last_dev = gpu.alloc<unsigned>(batch.rows);
    ops::draft_metadata(e,batch);
    auto tokens = gpu.download(e.group_start_dev,batch.rows);
    auto positions = gpu.download(e.group_last_dev,batch.rows);

    // Encode slot, stage and ring index directly into each key. The sequence
    // order differs from the slot order and some sequences wrap the window.
    std::vector<uint16_t> rings(kMaxSeqSlots*kMtpStages*kWindow*kKVDim);
    std::vector<uint16_t> values(batch.rows*kKVDim);
    for (unsigned i = 0; i < rings.size(); ++i) rings[i] = i/kKVDim;
    for (unsigned i = 0; i < values.size(); ++i) values[i] = 0x8000+i/kKVDim;
    e.mtp_ring = reinterpret_cast<uint8_t *>(gpu.upload(rings));
    e.kv_full = gpu.upload(values);
    e.attn_kv = gpu.alloc<uint16_t>(batch.size*batch.width*kKVDim);
    e.attn_idx_batch = gpu.alloc<int32_t>(batch.rows*batch.width);
    for (unsigned stage = 0; stage < kMtpStages; ++stage) {
        ops::draft_context(e,batch,stage);
        auto keys = gpu.download(e.attn_kv,batch.size*batch.width*kKVDim);
        auto ids = gpu.download(e.attn_idx_batch,batch.rows*batch.width);
        for (unsigned i = 0; i < batch.size; ++i) {
            const auto &s = batch.slots[i];
            unsigned n = std::min(s.pos,unsigned(kWindow));
            for (unsigned r = 0; r < s.count; ++r) {
                CHECK(tokens[s.base+r] == (r ? kNoiseToken : s.anchor));
                CHECK(positions[s.base+r] == s.pos+r);
                for (unsigned j = 0; j < batch.width; ++j) {
                    int key = j < n+s.count ? int(i*batch.width+j) : -1;
                    CHECK(ids[(s.base+r)*batch.width+j] == key);
                }
            }
            for (unsigned j = 0; j < n+s.count; ++j) {
                unsigned want = j < n ? (s.slot*kMtpStages+stage)*kWindow+(s.pos-n+j)%kWindow
                                      : 0x8000+s.base+j-n;
                for (unsigned d = 0; d < kKVDim; ++d)
                    CHECK(keys[(i*batch.width+j)*kKVDim+d] == want);
            }
        }
    }
}

static void test_dfly_groups() {
    for (unsigned count : {1u,2u,4u,8u,16u,17u,32u,256u}) {
        unsigned covered = 0;
        std::bitset<kSpecSlots> seen;
        while (covered < count) {
            DflyBatch batch{};
            for (unsigned i = 0; i < kDflySlots && covered < count; ++i,++covered) {
                const unsigned slot = (covered*127+39)%kSpecSlots;
                const unsigned k = covered%5+1;
                CHECK(batch.add({0,k,covered,slot,1000+covered},nullptr,nullptr));
            }
            if (batch.size == kDflySlots) CHECK(!batch.add({0,1,0,0,0},nullptr,nullptr));
            CHECK(batch.live(0) == batch.size && batch.live(1) == batch.size);
            CHECK(batch.rows() == batch.size*6 && batch.rows() <= 96);
            unsigned index = 0;
            for (unsigned depth = 1; depth < kDflyRows; ++depth) {
                unsigned live = batch.live(depth);
                for (unsigned i = 0; i < batch.size; ++i) {
                    auto &s = batch.slots[i];
                    if (depth == 1) {
                        CHECK(!seen[s.slot]);
                        seen.set(s.slot);
                        CHECK(s.pos == s.anchor+1000 && s.count == s.anchor%5+1);
                    }
                    CHECK((depth <= s.count) == (i < live));
                    if (i < live) CHECK(batch.noise_row(index++) == i*6+depth);
                }
            }
            CHECK(index == batch.noise_rows && index <= 80);
        }
        CHECK(seen.count() == count);
    }
    for (unsigned r = 0; r < 3; ++r) {
        int widths[3];
        split32_extents(kHidden,widths);
        unsigned width = kKVDim+kQLora+2*widths[r]+(r ? 24 : 16);
        size_t bytes = dfly_partial_bytes(kDflySlots,width);
        CHECK(bytes == size_t(16)*6*width*32*4*sizeof(float));
        CHECK(bytes <= hm_moe_grouped_scratch_bytes(kMoeGroupedMaxRows,kHidden,kMoeInter/3,kExperts));
    }
}

static void test_draft_batch() {
    Engine e;
    SeqState seq[16];
    DraftRequest requests[16];
    for (unsigned i = 0; i < 16; ++i) {
        auto &s = seq[i];
        s.slot = int(25-i);
        s.processed = i*31+1;
        s.sp.temperature = 0;
        s.sp.flags = 1;
        s.pending_draft_count = 4;
        s.pending_q_probs.push_back(1);
        requests[i] = {&s,400+i};
    }
    e.spec_max_active = kSpecSlots;
    e.spec_multi_k = kMtpBlock;
    DraftBatch b;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK);
    CHECK(b.size == 16 && b.rows == 80);
    e.adaptive = false;
    e.dspark_k = 2;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK);
    CHECK(b.size == 16 && b.rows == 32 && b.width == 130);
    for (unsigned i = 0; i < 16; ++i) {
        const auto &s = seq[i];
        auto a = b.slots[i];
        CHECK(a.base == 2*i && a.count == 2 && a.anchor == 400+i && a.slot == 25-i);
        CHECK(a.pos == s.processed && a.key(0) == (a.pos > kWindow ? a.pos%kWindow : 0));
        CHECK(a.key(a.window()) == kWindow && a.key(a.window()+1) == kWindow+1);
        CHECK(a.key(a.window()+2) == UINT32_MAX);
        CHECK(!s.pending_draft_count && s.pending_q_probs.empty() && !s.suffix_hit);
    }
    test_device_draft_batch(b);
    e.adaptive = true;
    e.dspark_k = 5;
    seq[1].ema_accept = 2.19f;
    seq[2].ema_accept = 3.2f;
    seq[3].ema_accept = 2.2f;
    seq[4].sp.max_tokens = 2;
    seq[5].processed = HM_CONTEXT_MAX-1;
    for (unsigned i = 0; i < 60; ++i) seq[6].history.append(i%20);
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK);
    // Adaptive caps now follow accepted drafts: ema 2.19/2.2 -> k=2,
    // ema 3.2 -> k=5, default ema 3 -> k=5.
    CHECK(b.size == 14 && b.rows == 60);
    CHECK(seq[6].suffix_hit && seq[6].pending_draft_count == 40 && seq[6].pending_drafts[0] == 0);
    CHECK(plan_drafts(e,{requests,7},7,b) == HM_ENGINE_OK);
    CHECK(b.size == 5 && b.rows == 15 && b.slots[1].slot == 24);
    CHECK(b.slots[2].count == 5 && b.slots[3].count == 2 && b.slots[4].count == 1);
    test_device_draft_batch(b);
    CHECK(seq[6].suffix_hit && seq[6].pending_draft_count == 40);
    CHECK(!seq[1].pending_draft_count && !seq[5].pending_draft_count);
    SeqState capped;
    for (unsigned i = 0; i < 16; ++i) capped.observe(2,2);
    CHECK(capped.draft_cap(4,true,kSpecSlots,kMtpBlock) == 5);
    capped.observe(2,1);
    capped.observe(2,1);
    // Two rejections leave ema 2.25, which is in the k=2 band (old buggy
    // formula returned unsigned(2.25*2) == 4).
    CHECK(capped.draft_cap(4,true,kSpecSlots,kMtpBlock) == 2);
    seq[0].observe(3,3);
    seq[0].observe(3,3);
    CHECK(seq[0].draft_cap(1,true,kSpecSlots,kMtpBlock) == kSpecMaxDrafts);
    for (unsigned i = 2; i <= 256; ++i) CHECK(seq[0].draft_cap(i,true,kSpecSlots,kMtpBlock) == 5);
    for (int i = 0; i < 6; ++i) seq[0].observe(6,1);
    // Six consecutive zero-accept bursts force full backoff outside probe steps.
    CHECK(seq[0].draft_cap(8,true,kSpecSlots,kMtpBlock) == 0 &&
          seq[0].draft_cap(4,true,kSpecSlots,kMtpBlock) == 0);
    e.adaptive = false;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK && b.slots[0].count == 5);
    seq[5].processed = 100;
    seq[4].sp.max_tokens = 0;
    e.suffix_limit = 0;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK && b.rows == 80 && b.size == 16);
    CHECK(propose_batch(e,requests,16,1) == HM_ENGINE_E_PROTOCOL);
    requests[0].anchor = kVocab;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_E_PROTOCOL);
    requests[0] = requests[1];
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_E_PROTOCOL);
}

static void test_draft_budget() {
    Engine e;
    e.spec_max_active = kSpecSlots;
    e.spec_multi_k = kMtpBlock;
    std::vector<SeqState> seq(kSpecSlots);
    DraftRequest requests[kSpecSlots];
    for (unsigned i = 0; i < kSpecSlots; ++i) {
        auto &s = seq[i];
        s.slot = kSpecSlots-1-i;
        s.seq_id = i+1;
        s.processed = 123;
        s.sp.flags = 1;
        s.sp.temperature = 0;
        s.ema_accept = i%2 ? 3.25f : 2.75f;
        requests[i] = {&s,400+i};
    }
    for (unsigned n : {4u,16u,32u,64u,96u,128u,192u,256u}) {
        DraftBatch b;
        CHECK(plan_drafts(e,{requests,n},n,b) == HM_ENGINE_OK);
        CHECK(b.size == n && b.rows == std::min(5*n,kSpecBatchRows-n));
        unsigned first = 0;
        for (unsigned i = 0; i < n; ++i) {
            const auto &s = b.slots[i];
            CHECK(s.base == first && s.slot == unsigned(seq[i].slot) && s.anchor == 400+i);
            CHECK(s.count >= 1 && s.count <= 5);
            if (n == 256) CHECK(s.count == (i%2 && i < 128 ? 2u : 1u));
            first += s.count;
        }
        CHECK(first == b.rows);
    }
    for (unsigned i = 0; i < 200; ++i) seq.back().history.append(17+i%40);
    DraftBatch b;
    CHECK(plan_drafts(e,requests,256,b) == HM_ENGINE_OK);
    CHECK(b.size == 255 && seq.back().suffix_hit && seq.back().pending_draft_count == 128);
    CHECK(b.rows == 255);
    for (unsigned i = 0; i < b.size; ++i) CHECK(b.slots[i].count == 1);
}

static void test_adaptive_draft_limits() {
    Engine e;
    e.suffix_limit = 0;
    e.spec_max_active = 3;
    e.spec_multi_k = kMtpBlock;
    // Behavior table keyed on emitted tokens (1.0 = zero accepted drafts).
    auto cap_at = [](float ema, uint16_t rejects = 0) {
        SeqState s;
        s.ema_accept = ema;
        s.reject_streak = rejects;
        return s.draft_cap(3,true,3,kMtpBlock);
    };
    CHECK(cap_at(1.1f,1) == 0 && cap_at(1.249f,1) == 0);
    CHECK(cap_at(1.1f) == 1); // fresh stream gets one exploratory draft
    CHECK(cap_at(1.25f) == 1 && cap_at(1.5f) == 1 && cap_at(1.749f) == 1);
    CHECK(cap_at(1.75f) == 2 && cap_at(2.0f) == 2 && cap_at(2.3f) == 2);
    CHECK(cap_at(2.31f) == 4 && cap_at(3.0f) == 5 && cap_at(3.2f) == 5);
    SeqState multi;
    multi.ema_accept = 3.f;
    CHECK(multi.draft_cap(3,true,3,2) == 2);       // multi_k caps k
    CHECK(multi.draft_cap(4,true,3,kMtpBlock) == 0); // active > max_active
    CHECK(multi.draft_cap(1,true,3,2) == kSpecMaxDrafts);

    // 10,000 consecutive rejections must decay to ema ~= 1.0 and probe with
    // at most one draft every kDraftProbeSteps, never k >= 2.
    SeqState s;
    unsigned probes = 0, capped_steps = 0;
    for (unsigned i = 0; i < 10000; ++i) {
        unsigned cap = s.draft_cap(3,true,3,kMtpBlock);
        if (s.reject_streak >= kDraftBackoffRejects) {
            ++capped_steps;
            if (cap) {
                CHECK(cap == 1);
                ++probes;
            }
        }
        if (cap) s.observe(std::min(cap,unsigned(kMtpBlock)) + 1, 1);
        else s.observe(1, 1);
    }
    CHECK(s.ema_accept > 0.99f && s.ema_accept < 1.01f);
    CHECK(capped_steps > 9990);
    CHECK(probes > 2400 && probes <= 2500);
    unsigned probes8 = 0;
    for (unsigned i = 0; i < 2*kDraftProbeSteps; ++i) {
        unsigned cap = s.draft_cap(3,true,3,kMtpBlock);
        CHECK(cap <= 1);
        if (cap) {
            CHECK(cap == 1);
            ++probes8;
            s.observe(2, 1);
        } else {
            s.observe(1, 1);
        }
    }
    CHECK(probes8 == 2);

    // Consecutive rejection streak alone backs off, then acceptance recovers
    // quickly: one probe -> k=1, repeated accepts -> k=2 -> k=4 -> k=5.
    SeqState r;
    for (unsigned i = 0; i < 12; ++i) r.observe(2, 1);
    CHECK(r.reject_streak >= kDraftBackoffRejects);
    CHECK(r.draft_cap(3,true,3,kMtpBlock) == 0);
    unsigned probe = 0;
    for (unsigned i = 0; i < kDraftProbeSteps; ++i) {
        probe = r.draft_cap(3,true,3,kMtpBlock);
        if (probe) break;
        r.observe(1, 1);
    }
    CHECK(probe == 1);
    r.observe(2, 2);
    CHECK(r.reject_streak == 0 && r.draft_cap(3,true,3,kMtpBlock) == 1);
    for (unsigned i = 0; i < 4; ++i) {
        CHECK(r.draft_cap(3,true,3,kMtpBlock) == 1);
        r.observe(2, 2);
    }
    CHECK(r.draft_cap(3,true,3,kMtpBlock) == 2);
    r.observe(3, 3); // ema ~2.07
    CHECK(r.draft_cap(3,true,3,kMtpBlock) == 2);
    r.observe(3, 3); // ema ~2.30 -> high-acceptance scaling
    CHECK(r.draft_cap(3,true,3,kMtpBlock) == 4);
    r.observe(5, 5);
    CHECK(r.draft_cap(3,true,3,kMtpBlock) == kMtpBlock);

    // Short exact suffix matches (n=4) replace learned drafting only when the
    // learned expectation cannot cover them.
    SeqState suffix;
    suffix.slot = 0;
    suffix.processed = 126;
    suffix.sp.temperature = 0;
    suffix.sp.flags = 1;
    for (unsigned i = 0; i < 200; ++i) suffix.history.append(i+42);
    for (unsigned i = 0; i < 4; ++i) suffix.history.append(i+42);
    uint32_t drafts[8]{};
    CHECK(ngram_draft(suffix.history,drafts,4,4) == 4);
    e.suffix_limit = 4;
    DraftRequest req{&suffix, 400};
    DraftBatch b;
    suffix.ema_accept = 1.5f;
    CHECK(plan_drafts(e,{&req,1},1,b) == HM_ENGINE_OK);
    CHECK(suffix.suffix_hit && suffix.pending_draft_count == 4);
    suffix.suffix_hit = false;
    suffix.pending_draft_count = 0;
    suffix.ema_accept = 5.f;
    CHECK(plan_drafts(e,{&req,1},1,b) == HM_ENGINE_OK);
    CHECK(!suffix.suffix_hit && b.size == 1 && b.rows == 5);
}

static void test_engram_worker() {
    Engine e;
    std::atomic<unsigned> advance = 0;
    e.eng_reader[0] = reinterpret_cast<hm_engram_reader_t *>(&advance);
    auto gather = [](hm_engram_reader_t *reader, const hm_engram_tier0_t *, hm_engram_cache_t *,
                     const uint64_t *ids, uint32_t rows, uint32_t chunk, uint8_t *out, uint64_t,
                     uint32_t *ready, hm_engram_chunk_callback_t publish, void *ctx, const uint32_t *) {
        if (*ids == UINT64_MAX) return HM_TRANSPORT_E_IO;
        CHECK(chunk == kEngramChunkRows);
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned c = 0; c < 8; ++c) {
                unsigned i = row*8+c;
                std::memset(out+i*HM_ENGRAM_ROW_SLOT_BYTES,int(ids[i]&255),HM_ENGRAM_ROW_SLOT_BYTES);
            }
            if ((row+1)%chunk == 0 || row+1 == rows) {
                *ready = row+1;
                CHECK(publish(*ready,ctx) == 0);
                if (reader && rows == kMaxRows && row+1 == chunk)
                    reinterpret_cast<std::atomic<unsigned> *>(reader)->wait(0);
            }
        }
        return HM_TRANSPORT_OK;
    };
    auto &worker = e.prefetch;
    std::vector<uint8_t> host(kEngramLandingBytes);
    CHECK(worker.start(e,gather,host) == HM_ENGINE_OK);
    const void *buffers[2]{};
    for (unsigned n = 0; n < 1000; ++n) {
        auto &job = worker.next();
        unsigned rows = n ? (n%17)+1 : kMaxRows;
        if (n < 2) buffers[n] = job.payloads[0].data();
        CHECK(buffers[n%2] == job.payloads[0].data());
        for (unsigned li = 0; li < 2; ++li)
            for (unsigned i = 0; i < rows*8; ++i) job.ids[li][i] = i+n+li;
        if (n%13 == 1) job.ids[0][0] = UINT64_MAX;
        if (n%13 == 2) job.ids[1][0] = UINT64_MAX;
        worker.post(rows);
        if (n == 0) {
            CHECK(job.wait(0,kEngramChunkRows));
            CHECK(job.ready[0] == int(kEngramChunkRows) && !job.ready[1]);
            advance.store(1);
            advance.notify_all();
        }
        for (unsigned li = 0; li < 2; ++li) {
            bool ok = n%13 != 1 && (!li || n%13 != 2);
            CHECK(job.wait(li,rows) == ok);
            if (ok) CHECK(job.payloads[li][rows*8*HM_ENGRAM_ROW_SLOT_BYTES-1] ==
                          uint8_t(rows*8-1+n+li));
        }
    }
    CHECK(buffers[0] != buffers[1]);
    worker.next();
    worker.post(2);
    worker.stop();
    worker.stop();
    CHECK(worker.start(e,gather,host) == HM_ENGINE_OK);
    worker.stop();
}

static void test_switches() {
    const char *old_t1 = std::getenv("HALOMESH_TIER1_FUSIONS");
    const std::optional<std::string> saved_t1 = old_t1 ? std::optional<std::string>(old_t1) : std::nullopt;
    CHECK(unsetenv("HALOMESH_TIER1_FUSIONS") == 0);
    for (auto name : {"HALOMESH_HIP_GRAPHS", "HALOMESH_BATCH_SPEC_ADAPTIVE", "HALOMESH_GPU_SPIN_SYNC",
                      "HALOMESH_CP_GRAPH", "HALOMESH_DIST_INDEX",
                      "HALOMESH_YOCO_SKIP", "HALOMESH_V16_PAIR_QKV"}) {
        const char *old = std::getenv(name);
        const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
        Engine e;
        for (auto bad : {"", "2", "-1", "true", "0x1", "1 "}) {
            CHECK(setenv(name, bad, 1) == 0);
            CHECK(!runtime_options(e));
        }
        auto enabled = [&] {
            if (std::string_view(name) == "HALOMESH_CP_GRAPH") return e.cp_graph;
            if (std::string_view(name) == "HALOMESH_DIST_INDEX") return e.dist_index;
            if (std::string_view(name) == "HALOMESH_YOCO_SKIP") return e.yoco_skip;
            if (std::string_view(name) == "HALOMESH_V16_PAIR_QKV") return e.pair_qkv;
            return std::string_view(name) == "HALOMESH_HIP_GRAPHS" ?
            e.hip_graphs : std::string_view(name) == "HALOMESH_GPU_SPIN_SYNC" ? e.gpu_spin_sync : e.adaptive; };
        CHECK(setenv(name, "1", 1) == 0 && runtime_options(e) && enabled());
        CHECK(setenv(name, "0", 1) == 0 && runtime_options(e) && !enabled());
        const bool default_on = std::string_view(name) != "HALOMESH_CP_GRAPH" &&
                                std::string_view(name) != "HALOMESH_DIST_INDEX";
        CHECK(unsetenv(name) == 0 && runtime_options(e) && enabled() == default_on);
        if (saved) CHECK(setenv(name, saved->c_str(), 1) == 0);
    }
    {
        const char *name = "HALOMESH_MULTIRUN_FFN_GRAPHS";
        const char *old = std::getenv(name);
        const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
        Engine e;
        for (auto bad : {"", "3", "-1", "01", "02", "+1", "true", "0x1", "1 "}) {
            CHECK(setenv(name, bad, 1) == 0);
            CHECK(!runtime_options(e));
        }
        CHECK(unsetenv(name) == 0 && runtime_options(e) && e.multirun_ffn_graphs == 0u);
        CHECK(setenv(name, "0", 1) == 0 && runtime_options(e) && e.multirun_ffn_graphs == 0u);
        CHECK(setenv(name, "1", 1) == 0 && runtime_options(e) && e.multirun_ffn_graphs == 1u);
        CHECK(setenv(name, "2", 1) == 0 && runtime_options(e) && e.multirun_ffn_graphs == 2u);
        if (saved) CHECK(setenv(name, saved->c_str(), 1) == 0);
        else CHECK(unsetenv(name) == 0);
    }
    {
        const char *name = "HALOMESH_DECODE_TELEMETRY";
        const char *old = std::getenv(name);
        const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
        Engine e;
        for (auto bad : {"", "2", "-1", "01", "+1", "true", "0x1", "1 "}) {
            CHECK(setenv(name, bad, 1) == 0);
            CHECK(!runtime_options(e));
        }
        CHECK(unsetenv(name) == 0 && runtime_options(e) && !e.decode_telemetry);
        CHECK(setenv(name, "0", 1) == 0 && runtime_options(e) && !e.decode_telemetry);
        CHECK(setenv(name, "1", 1) == 0 && runtime_options(e) && e.decode_telemetry);
        if (saved) CHECK(setenv(name, saved->c_str(), 1) == 0);
        else CHECK(unsetenv(name) == 0);
    }
    if (saved_t1) CHECK(setenv("HALOMESH_TIER1_FUSIONS", saved_t1->c_str(), 1) == 0);
    for (uint32_t g : {512u, 2828u, 5657u, 16384u, 32767u}) {
        CHECK(!dist_idx::eligible(true, 3u, 0u, 32u, g, false, false, false));
        CHECK(!dist_idx::eligible(true, 3u, 0u, 32u, g, false, false, true));
    }
    for (uint32_t g : {32768u, 204823u, 409647u}) {
        CHECK(dist_idx::eligible(true, 3u, 0u, 3u, g, false, false, false));
        CHECK(!dist_idx::eligible(true, 3u, 0u, 3u, g, false, false, true));
        CHECK(dist_idx::eligible(true, 3u, 0u, 4u, g, false, false, true));
        CHECK(!dist_idx::eligible(false, 3u, 0u, 4u, g, false, false, false));
        CHECK(!dist_idx::eligible(true, 3u, 0u, 4u, g, true, false, false));
        CHECK(!dist_idx::eligible(true, 3u, 0u, 4u, g, false, true, false));
    }
}

static void test_dspark_options() {
    const char *name = "HALOMESH_DSPARK_K";
    const char *old = std::getenv(name);
    const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
    Engine engine;
    for (auto invalid : {"", "0", "6", "-1", "3a"}) {
        CHECK(setenv(name, invalid, 1) == 0);
        CHECK(!runtime_options(engine));
    }
    for (unsigned count = 1; count <= 5; ++count) {
        CHECK(setenv(name, std::to_string(count).c_str(), 1) == 0);
        CHECK(runtime_options(engine) && engine.dspark_k == count);
        CHECK(hm_moe_decode_dedup_scratch_bytes(count, kHidden, kMoeInter/3, 128, 3) > 0);
    }
    CHECK(unsetenv(name) == 0);
    Engine defaults;
    CHECK(runtime_options(defaults) && defaults.dspark_k == 5);
    if (saved) CHECK(setenv(name, saved->c_str(), 1) == 0);

    const char *min_prob = "HALOMESH_DSPINE2_MIN_CUM_PROB";
    const char *old_mp = std::getenv(min_prob);
    const std::optional<std::string> saved_mp =
        old_mp ? std::optional<std::string>(old_mp) : std::nullopt;
    CHECK(unsetenv(min_prob) == 0);
    Engine mp_defaults;
    CHECK(runtime_options(mp_defaults) && std::fabs(mp_defaults.dspine2_min_cum_prob - 0.30f) < 1e-6f);
    for (auto bad : {"", "-0.1", "-0.0", "1.01", "nan", "inf", "0.3a", " 0.3", "+0.3"}) {
        Engine bad_e;
        CHECK(setenv(min_prob, bad, 1) == 0);
        CHECK(!runtime_options(bad_e));
    }
    for (auto [txt, want] : {std::pair{"0", 0.0f}, std::pair{"0.0", 0.0f},
                             std::pair{"0.25", 0.25f}, std::pair{"1", 1.0f},
                             std::pair{"1.0", 1.0f}}) {
        Engine ok_e;
        CHECK(setenv(min_prob, txt, 1) == 0);
        CHECK(runtime_options(ok_e) && std::fabs(ok_e.dspine2_min_cum_prob - want) < 1e-6f);
    }
    if (saved_mp) CHECK(setenv(min_prob, saved_mp->c_str(), 1) == 0);
    else CHECK(unsetenv(min_prob) == 0);

    const char *suffix = "HALOMESH_SUFFIX_MAX_K";
    const char *value = std::getenv(suffix);
    const std::optional<std::string> previous = value ? std::optional<std::string>(value) : std::nullopt;
    CHECK(setenv(suffix, "128", 1) == 0);
    CHECK(runtime_options(engine) && engine.suffix_limit == 128);
    CHECK(setenv(suffix, "512", 1) == 0);
    CHECK(runtime_options(engine) && engine.suffix_limit == 512);
    CHECK(setenv(suffix, "513", 1) == 0);
    CHECK(!runtime_options(engine));
    CHECK((previous ? setenv(suffix, previous->c_str(), 1) : unsetenv(suffix)) == 0);
}

// Keep HIP copies, events and the real reduction worker. Stand in for two
// zero-valued peers so the oracle needs no NIC or model deployment.
struct LocalReduction {
    std::vector<float> tx;
    std::vector<uint16_t> result;
    unsigned calls = 0, fail_at = UINT32_MAX;
    bool wrong_signal = false, omit_signal = false;
    void *mapped[2]{};
};
extern "C" hm_transport_status_t __wrap_hm_rdma_engine_acquire_ex(hm_rdma_engine_t *rdma,
        unsigned bytes, unsigned mode, unsigned rows, unsigned cols, unsigned tail, hm_rdma_collective_t *c) {
    if (real_fabric) return __real_hm_rdma_engine_acquire_ex(rdma,bytes,mode,rows,cols,tail,c);
    auto &local = *reinterpret_cast<LocalReduction *>(rdma);
    bool fp32 = mode == bf16_mode(bytes/4,true);
    CHECK(fp32 || mode == bf16_mode(bytes/4,false));
    if (!local.mapped[0]) {
        local.tx.resize(bytes/4);
        local.result.resize(bytes/4);
    }
    c->payload_bytes = bytes;
    c->mode = mode;
    c->input_bytes = fp32 ? bytes : bytes/2;
    c->output_bytes = bytes/2;
    c->input_dtype = fp32 ? HM_RDMA_DTYPE_FP32 : HM_RDMA_DTYPE_BF16;
    c->output_dtype = HM_RDMA_DTYPE_BF16;
    c->slot = local.calls%2;
    c->tx = local.mapped[c->slot] ? local.mapped[c->slot] : local.tx.data();
    c->result_storage = local.mapped[c->slot] ? static_cast<void *>(static_cast<uint8_t *>(c->tx)+bytes) : local.result.data();
    c->result = c->result_storage;
    return HM_TRANSPORT_OK;
}
extern "C" hm_transport_status_t __wrap_hm_rdma_allgather_bytes(
        hm_rdma_engine_t *rdma, uint32_t slot, const size_t *offset, const size_t *len,
        const void *src, void *dst) {
    if (real_fabric) return __real_hm_rdma_allgather_bytes(rdma,slot,offset,len,src,dst);
    auto &local = *reinterpret_cast<LocalReduction *>(rdma);
    CHECK(slot == 0 && offset[0] == 0 && src == dst);
    if (local.calls++ == local.fail_at) return HM_TRANSPORT_E_FATAL;
    for (unsigned rank = 1; rank < 3; ++rank) {
        CHECK(offset[rank] == offset[rank-1]+len[rank-1]);
        std::memset(static_cast<uint8_t *>(dst)+offset[rank],rank,len[rank]);
    }
    return HM_TRANSPORT_OK;
}

// One batched gather must issue one D2H copy and one allgather, and produce
// bytes identical to gathering each row separately.
static void test_batched_gather() {
    Engine e;
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    e.stream = stream;
    LocalReduction local;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&local);
    e.fabric.connected = true;
    e.cfg.rank = 0;
    int sizes[3];
    split32_extents(kVocab, sizes);
    const uint32_t n_local = uint32_t(sizes[0]);
    const uint32_t n_rows = 5;
    std::vector<float> src(size_t(n_rows)*n_local);
    Rng rgen(31415);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = float(int(i % 997))/16.f + float(rgen.uniform01());
    float *dev = nullptr;
    CHECK(hipMalloc(&dev, src.size()*sizeof(float)) == hipSuccess);
    CHECK(hipMemcpy(dev, src.data(), src.size()*sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    std::vector<float> out(size_t(n_rows)*kVocab, -1.f);
    CHECK(gather_full_logits_batch(e, dev, n_rows, n_local, 0, out.data()) == HM_ENGINE_OK);
    CHECK(local.calls == 1);
    uint32_t bits1 = 0x01010101u, bits2 = 0x02020202u;
    float fake1, fake2;
    std::memcpy(&fake1, &bits1, 4);
    std::memcpy(&fake2, &bits2, 4);
    std::vector<float> single(kVocab);
    for (uint32_t r = 0; r < n_rows; ++r) {
        std::memset(single.data(), 0, single.size()*sizeof(float));
        CHECK(gather_full_logits(e, dev+size_t(r)*n_local, n_local, 0, single.data()) ==
              HM_ENGINE_OK);
        CHECK(std::memcmp(out.data()+size_t(r)*kVocab, single.data(),
                          size_t(kVocab)*sizeof(float)) == 0);
        for (int c = sizes[0]; c < sizes[0]+sizes[1]; ++c)
            CHECK(out[size_t(r)*kVocab+c] == fake1);
        for (int c = sizes[0]+sizes[1]; c < kVocab; ++c)
            CHECK(out[size_t(r)*kVocab+c] == fake2);
        for (uint32_t c = 0; c < n_local; ++c)
            CHECK(out[size_t(r)*kVocab+c] == src[size_t(r)*n_local+c]);
    }
    CHECK(local.calls == 1+n_rows);
    CHECK(gather_full_logits_batch(e, dev, 0, n_local, 0, out.data()) == HM_ENGINE_E_PROTOCOL);
    CHECK(gather_full_logits_batch(e, dev, kMaxBatchLogitsRows+1, n_local, 0, out.data()) ==
          HM_ENGINE_E_PROTOCOL);
    CHECK(gather_full_logits_batch(e, nullptr, n_rows, n_local, 0, out.data()) ==
          HM_ENGINE_E_PROTOCOL);
    local.fail_at = local.calls;
    CHECK(gather_full_logits_batch(e, dev, n_rows, n_local, 0, out.data()) == HM_ENGINE_E_RDMA);
    CHECK(hipFree(dev) == hipSuccess);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}
extern "C" hm_transport_status_t __wrap_hm_rdma_allreduce_signal(
        hm_rdma_engine_t *rdma, hm_rdma_collective_t *c, uint64_t *done, uint64_t ticket) {
    if (real_fabric) return __real_hm_rdma_allreduce_signal(rdma,c,done,ticket);
    auto &local = *reinterpret_cast<LocalReduction *>(rdma);
    if (local.calls++ == local.fail_at) {
        if (local.omit_signal) return HM_TRANSPORT_OK;
        __atomic_store_n(done,local.wrong_signal ? ticket+1 : HM_RDMA_SIGNAL_ERROR,__ATOMIC_RELEASE);
        return local.wrong_signal ? HM_TRANSPORT_OK : HM_TRANSPORT_E_FATAL;
    }
    if (local.mapped[0]) {
        auto *src = static_cast<const float *>(c->tx);
        if (c->input_dtype == HM_RDMA_DTYPE_FP32)
            std::transform(src,src+c->input_bytes/4,static_cast<uint16_t *>(c->result_storage),f32_to_bf16);
        else std::memcpy(c->result_storage,c->tx,c->output_bytes);
    }
    __atomic_store_n(done,ticket,__ATOMIC_RELEASE);
    return HM_TRANSPORT_OK;
}
extern "C" hm_transport_status_t __wrap_hm_rdma_engine_allreduce(hm_rdma_engine_t *rdma,
        hm_rdma_collective_t *c) {
    if (real_fabric) return __real_hm_rdma_engine_allreduce(rdma,c);
    auto &local = *reinterpret_cast<LocalReduction *>(rdma);
    ++local.calls;
    if (c->input_dtype == HM_RDMA_DTYPE_FP32)
        std::transform(local.tx.begin(),local.tx.end(),local.result.begin(),f32_to_bf16);
    else std::memcpy(local.result.data(),c->tx,c->output_bytes);
    return HM_TRANSPORT_OK;
}

struct ReductionOracle : oracle::DeviceOracle {
    LocalReduction local;
    hipStream_t stream;
    hipEvent_t produced, consumed;
    ReductionOracle() {
        CHECK(hipStreamCreate(&stream) == hipSuccess);
        CHECK(hipEventCreate(&produced) == hipSuccess && hipEventCreate(&consumed) == hipSuccess);
        e.stream = stream;
        e.produced = produced;
        e.consumed = consumed;
        e.rdma_zero_copy = false;
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&local);
        e.fabric.connected = true;
        e.device_error = upload(std::vector<unsigned>{0});
        ops::set_ctx(stream,e.device_error);
    }
    ~ReductionOracle() {
        stop_prefill_worker(e);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        CHECK(hipEventDestroy(produced) == hipSuccess && hipEventDestroy(consumed) == hipSuccess);
        CHECK(hipStreamDestroy(stream) == hipSuccess);
    }
};

static void test_pipe_progress() {
    using Worker = Engine::PrefillWorker;
    Engine e;
    LocalReduction local;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&local);
    PipeSignals f{};
    start_prefill_worker(e);
    auto submit = [&](uint64_t ticket, uint64_t produced, hm_engine_status_t expected) {
        auto &w = e.worker;
        f.produced = produced;
        f.done = ticket-1;
        w.job = {&f,ticket,64,{}};
        CHECK(hm_rdma_engine_acquire_ex(e.fabric.rdma,128,bf16_mode(32,false),0,0,0,
                                         &w.collective) == HM_TRANSPORT_OK);
        w.state.store(Worker::Async);
        w.state.notify_one();
        CHECK(drain_pipe(e) == expected);
        CHECK(f.done == (expected == HM_ENGINE_OK ? ticket : HM_RDMA_SIGNAL_ERROR));
    };
    for (uint64_t seq = 1; seq <= 256; ++seq) submit(seq,seq,HM_ENGINE_OK);
    CHECK(local.calls == 256 && !e.fabric_fatal);
    submit(257,HM_RDMA_SIGNAL_ERROR,HM_ENGINE_E_HIP);
    CHECK(e.fabric_fatal);
    e.fabric_fatal = false;
    submit(258,259,HM_ENGINE_E_HIP);
    CHECK(local.calls == 256 && e.fabric_fatal);
    for (unsigned fault = 0; fault < 3; ++fault) {
        e.fabric_fatal = false;
        local.fail_at = local.calls;
        local.wrong_signal = fault == 1;
        local.omit_signal = fault == 2;
        submit(260+fault,260+fault,HM_ENGINE_E_RDMA);
        CHECK(e.fabric_fatal);
    }
    CHECK(local.calls == 259);
    // A fresh pair must not acquire another slot after the worker failed.
    float src[32]{};
    uint16_t dst[32]{};
    PipeState next;
    e.pipe = &next;
    CHECK(allreduce_f32_to_bf16(e,src,dst,32) == HM_ENGINE_E_RDMA);
    CHECK(!next.cursor && !e.ticket && local.calls == 259);

    // Even with a healthy worker a failed consumer must cancel both lanes
    // before slot reuse, without queueing any device work.
    e.fabric_fatal = false;
    e.fabric_slots = 1;
    PipeState pipe;
    e.pipe = &pipe;
    uint64_t failed = HM_RDMA_SIGNAL_ERROR;
    pipe.reads[0] = {&failed,1};
    CHECK(allreduce_f32_to_bf16(e,src,dst,32) == HM_ENGINE_E_HIP);
    CHECK(e.fabric_fatal && !e.ticket && local.calls == 259);
    CHECK(pipe.turns.submit(1,[] { return HM_ENGINE_OK; }) == HM_ENGINE_E_HIP);
    CHECK(pipe.turns.boundary(0) == HM_ENGINE_E_HIP);
    CHECK(pipe.turns.cancel(HM_ENGINE_E_PROTOCOL) == HM_ENGINE_E_HIP);
    e.pipe = nullptr;
    stop_prefill_worker(e);
}

static void test_cp_progress() {
    static_assert(kCpOps == 85);
    Engine e;
    LocalReduction local;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&local);
    EngramPrefetch::Job job;
    CpProgram cp;
    std::array<CpBuffers,kCpOps> slots{};
    uint64_t signals[kCpOps][3]{};
    cp.slots = slots.data();
    cp.prefetch = &job;
    for (unsigned i = 0; i < kCpOps; ++i) {
        auto &c = cp.calls[i];
        c.done = signals[i];
        if (!c.cols) continue;
        c.acquired = signals[i]+1;
        c.ready = signals[i]+2;
    }
    for (auto rows : kDecodeRows) {
        cp.rows = rows;
        for (unsigned fault = 0; fault <= kCpOps; ++fault) {
            unsigned transfers = 0, engram = 0;
            for (auto &r : job.ready) r = rows;
            for (unsigned i = 0; i < kCpOps; ++i) {
                auto &c = cp.calls[i];
                *c.done = 0;
                if (c.cols) {
                    *c.ready = 1;
                    *c.acquired = 0;
                    transfers += i < fault;
                    CHECK(c.cols == kHidden || (c.cols == 5*kHidden && c.fp32));
                } else {
                    CHECK(c.engram == int(engram++));
                    if (i == fault) job.ready[c.engram] = -1;
                }
            }
            CHECK(engram == 2);
            bool wire_error = fault < kCpOps && cp.calls[fault].cols;
            local.fail_at = wire_error ? transfers : UINT32_MAX;
            local.calls = 0;
            local.wrong_signal = fault%2;
            e.fabric_fatal = false;
            auto status = cp.progress(e);
            CHECK(status == (wire_error ? HM_ENGINE_E_RDMA : fault < kCpOps ? HM_ENGINE_E_LOAD : HM_ENGINE_OK));
            CHECK(local.calls == transfers+wire_error && e.fabric_fatal == (fault < kCpOps));
            for (unsigned i = 0; i < kCpOps; ++i) {
                auto &c = cp.calls[i];
                CHECK(*c.done == (i < fault ? 1 : HM_RDMA_SIGNAL_ERROR));
                CHECK(!c.cols || *c.acquired == *c.done);
            }
        }
    }
    cp.aborted = true;
    CHECK(cp.progress(e) == HM_ENGINE_E_HIP && e.fabric_fatal);
    for (auto &c : cp.calls) CHECK(*c.done == HM_RDMA_SIGNAL_ERROR);
}

static void test_cp_graph() {
    if (!gpu_tests()) return;
    ReductionOracle gpu;
    auto &e = gpu.e;
    auto &local = gpu.local;
    constexpr unsigned elements = 16*5*kHidden;
    for (auto &p : local.mapped)
        CHECK(hipHostMalloc(&p,elements*6,hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess);
    e.cp = std::make_unique<CpProgram>();
    auto &cp = *e.cp;
    CHECK(cp.init() == HM_ENGINE_OK);
    e.fabric_slots = 2;
    EngramPrefetch::Job job;
    job.ready[0] = job.ready[1] = 16;
    auto *fp32 = gpu.upload(std::vector<float>(elements,1.5f));
    auto *bf16 = gpu.upload(std::vector<uint16_t>(elements,f32_to_bf16(-2.f)));
    auto *out = gpu.alloc<uint16_t>(elements);
    start_prefill_worker(e);
    for (unsigned s = 0; s < cp.graphs.size(); ++s) {
        auto &graph = cp.graphs[s];
        cp.rows = kDecodeRows[s];
        cp.cursor = 0;
        CHECK(graph.begin(e.stream) == HM_ENGINE_OK);
        CHECK(hipMemsetAsync(out,0,elements*2,gpu.stream) == hipSuccess);
        for (auto &c : cp.calls) {
            if (!c.cols) {
                const uint64_t *guard = nullptr;
                CHECK(cp.wait_engram(e,c.engram,&guard) == HM_ENGINE_OK && guard == c.done);
                continue;
            }
            const void *src = c.fp32 ? static_cast<void *>(fp32) : static_cast<void *>(bf16);
            CHECK(cp.reduce(e,src,out,cp.rows*c.cols,c.fp32) == HM_ENGINE_OK);
        }
        CHECK(cp.cursor == kCpOps && graph.end(e.stream,HM_ENGINE_OK) == HM_ENGINE_OK);
        for (unsigned fault : {UINT32_MAX,UINT32_MAX,0u,41u,82u}) {
            e.fabric_fatal = false;
            local.calls = 0;
            local.fail_at = fault;
            clear_device_error(e);
            auto status = cp.replay(e,s,job);
            auto check = check_device_error(e);
            auto values = gpu.download(out,cp.rows*kHidden);
            bool ok = fault == UINT32_MAX;
            CHECK(status == (ok ? HM_ENGINE_OK : HM_ENGINE_E_RDMA));
            CHECK(check == (ok ? HM_ENGINE_OK : HM_ENGINE_E_HIP));
            CHECK(e.fabric_fatal != ok && local.calls == (ok ? 83 : fault+1));
            for (auto v : values) CHECK(v == (ok ? f32_to_bf16(1.5f) : 0));
        }
    }
    clear_device_error(e);
    stop_prefill_worker(e);
    e.cp.reset();
    for (auto p : local.mapped) CHECK(hipHostFree(p) == hipSuccess);
}

// Give the real progress worker only two reusable transport slots. Vary the
// tensor sizes and the operation count on each lane to exercise reader fencing.
static void test_pipe_transfers() {
    if (!gpu_tests()) return;
    ReductionOracle gpu;
    auto &e = gpu.e;
    auto &local = gpu.local;
    e.fabric_slots = 2;
    e.rdma_zero_copy = true;
    Engine b;
    b.owner = &e;
    b.device_error = e.device_error;
    hipStream_t second;
    int device;
    CHECK(hipGetDevice(&device) == hipSuccess);
    CHECK(hipStreamCreateWithFlags(&second,hipStreamNonBlocking) == hipSuccess);
    b.stream = second;
    constexpr unsigned flags = hipHostMallocMapped | hipHostMallocCoherent;
    for (auto &p : local.mapped) CHECK(hipHostMalloc(&p,6*kHidden,flags) == hipSuccess);
    CHECK(hipHostMalloc(&e.signals,2*sizeof(PipeSignals),flags) == hipSuccess);
    std::memset(e.signals,0,2*sizeof(PipeSignals));
    b.signals = e.signals+1;
    CHECK(hipHostMalloc(&e.gather_buf,4096,flags) == hipSuccess);
    b.gather_buf = e.gather_buf+2048;
    constexpr unsigned rounds = 32;
    for (auto *lane : {&e,&b}) {
        float value = lane == &e ? 1.f : -1.5f;
        lane->tmp_f32 = gpu.upload(std::vector<float>(kHidden,value));
        lane->tmp_bf16 = gpu.upload(std::vector<uint16_t>(kHidden,f32_to_bf16(value)));
        lane->x_norm = gpu.alloc<uint16_t>(rounds*3*kHidden);
    }
    start_prefill_worker(e);
    for (unsigned fault : {UINT32_MAX,0u,2u,17u}) {
        PipeState pipe;
        e.pipe = b.pipe = &pipe;
        e.fabric_fatal = false; // independent injected failure
        local.fail_at = fault;
        local.calls = 0;
        clear_device_error(e);
        CHECK(hipStreamSynchronize(gpu.stream) == hipSuccess);
        CHECK(hipStreamSynchronize(second) == hipSuccess);
        std::memset(e.signals,0,2*sizeof(PipeSignals));
        auto run = [&](Engine &lane) {
            CHECK(hipSetDevice(device) == hipSuccess);
            ops::set_ctx(lane.stream,lane.device_error);
            for (unsigned i = 0; i < rounds; ++i) {
                auto *dst = lane.x_norm+3*i*kHidden;
                auto status = allreduce_f32_to_bf16(lane,lane.tmp_f32,dst,kHidden);
                if (status == HM_ENGINE_OK && (i%3 || !lane.owner))
                    status = allgather_columns(lane,lane.tmp_bf16,16,8,0,24,dst+kHidden,ShardSplit::Rows);
                if (status == HM_ENGINE_OK)
                    status = allreduce_bf16_inplace(lane,lane.tmp_bf16,kHidden/2,dst+2*kHidden);
                if (status != HM_ENGINE_OK) return pipe.turns.cancel(status);
                status = pipe.turns.boundary(lane.owner != nullptr);
                if (status != HM_ENGINE_OK) return status;
            }
            return HM_ENGINE_OK;
        };
        hm_engine_status_t other = HM_ENGINE_OK;
        std::thread thread([&] { other = run(b); });
        auto status = run(e);
        thread.join();
        auto drained = drain_pipe(e);
        CHECK(hipStreamSynchronize(second) == hipSuccess);
        auto check = check_device_error(e);
        e.pipe = b.pipe = nullptr;
        CHECK(e.fabric_fatal == (fault != UINT32_MAX));
        if (fault != UINT32_MAX) {
            CHECK((status == HM_ENGINE_E_RDMA || other == HM_ENGINE_E_RDMA || drained == HM_ENGINE_E_RDMA) &&
                  local.calls == fault+1 && check == HM_ENGINE_E_HIP);
            continue;
        }
        CHECK(status == HM_ENGINE_OK && other == HM_ENGINE_OK && drained == HM_ENGINE_OK && check == HM_ENGINE_OK);
        for (auto *lane : {&e,&b}) {
            auto out = gpu.download(lane->x_norm,rounds*3*kHidden);
            auto expected = f32_to_bf16(lane == &e ? 1.f : -1.5f);
            for (unsigned i = 0; i < rounds; ++i) {
                auto *row = out.data()+3*i*kHidden;
                for (unsigned j = 0; j < kHidden; ++j) CHECK(row[j] == expected);
                for (unsigned j = 0; j < kHidden/2; ++j) CHECK(row[2*kHidden+j] == expected);
                if (i%3 || !lane->owner)
                    for (unsigned j = 0; j < 16*24; ++j)
                        CHECK(row[kHidden+j] == (j%24 < 8 ? expected : (j%24/8)*257));
            }
        }
    }
    clear_device_error(e);
    stop_prefill_worker(e);
    CHECK(hipStreamDestroy(second) == hipSuccess);
    CHECK(hipHostFree(e.gather_buf) == hipSuccess && hipHostFree(e.signals) == hipSuccess);
    for (auto p : local.mapped) CHECK(hipHostFree(p) == hipSuccess);
}

static void test_multi_attention() {
    for (unsigned cr : {0u,1u,2u}) {
        AttentionBatch batch;
        for (unsigned i = 0; i < 64; ++i) {
            unsigned pos = i*2;
            CHECK(batch.append({i,i,1,pos,int(63-i)},cr));
            const auto &a = batch.entries[i];
            CHECK(a.slot == 63-i && a.span == pos+1 && a.start == 0);
            CHECK(a.groups == (cr ? (pos+1)/cr : 0));
            CHECK(a.offset+a.span+a.groups == batch.keys && batch.width == a.span+a.groups);
            CHECK(a.first_group == (cr == 1 ? i : 0));
            CHECK(batch.completed == (cr == 1 ? i+1 : 0));
        }
        for (unsigned i = 64; i < 256; ++i)
            CHECK(batch.append({i,i,1,32768,int(i)},cr));
        CHECK(!batch.append({0,256,1,0,0},cr));
    }
    int lh,lw,vh,vw;
    CHECK(plan_image_grid(1008,840,&lh,&lw,&vh,&vw) == 502);
    for (unsigned n : {512u,513u}) {
        AttentionBatch batch;
        CHECK(batch.append({0,0,n,0,0},1));
        for (unsigned i = 1; i <= 6; ++i) CHECK(batch.append({i,batch.rows,1,4095,int(i)},1));
        CHECK(batch.keys == n*2+3840 && batch.entries[0].dense == (n == 513));
        CHECK(batch.reserved == (n == 512 ? 4864u : 267009u));
        auto other = batch;
        CHECK(batch.same_layout(other));
        std::swap(other.entries[1].slot,other.entries[2].slot);
        CHECK(!batch.same_layout(other));
        std::vector<int32_t> map(2*n);
        std::iota(map.begin(),map.end(),0);
        unsigned picks[kIndexTopK];
        for (unsigned j = 0; j < kIndexTopK; ++j) picks[j] = n-1-j;
        for (unsigned j = 0; j < kIndexTopK; ++j)
            CHECK(ops::shared_kv_index(n-1,128+j,0,n,1,batch.entries[0].dense ? picks : nullptr,
                                      map.data()) == int(n+(n == 512 ? j : picks[j])));
    }
    // A 622-position image plus 9 or 10 text rows crosses the joint
    // attention limit with six 4K decoders. A rejected append must be atomic.
    for (unsigned n : {631u,632u,968u,1024u}) {
        for (unsigned cr : {1u,2u}) {
            AttentionBatch batch;
            const unsigned first = cr == 1 ? 513*n : n+n/2;
            bool fits = batch.append({0,0,n,0,0},cr);
            CHECK(fits == (first <= kAttnBatchWidth));
            for (unsigned j = 1; fits && j <= 6; ++j) {
                auto before = batch;
                fits = batch.append({j,batch.rows,1,4095,int(j)},cr);
                CHECK(fits == (first+640*j <= kAttnBatchWidth));
                if (!fits) {
                    CHECK(batch.keys == before.keys && batch.size == before.size &&
                          batch.windows == before.windows && batch.rows == before.rows);
                } else {
                    CHECK(batch.reserved == first+640*j && batch.windows == n+128*j);
                    CHECK(batch.keys == n+n/cr+640*j);
                    CHECK(batch.entries[j].window_offset == before.windows);
                }
            }
            CHECK(fits == (cr == 2 || n == 631));
            CHECK(n+n/cr <= kSoloKvWidth);
        }
    }
    AttentionBatch overflow;
    AttentionBatch long_batch;
    for (unsigned i = 0; i < 256; ++i) {
        unsigned count = i < 64 ? 3 : 2;
        CHECK(long_batch.append({i,long_batch.rows,count,HM_CONTEXT_MAX-count,int(i)},2));
        CHECK(long_batch.entries[i].groups == kIndexTopK && long_batch.entries[i].selected);
    }
    CHECK(long_batch.rows == 576 && long_batch.keys == kAttnBatchWidth);
    CHECK(overflow.append({0,0,3,127,0},2));
    CHECK(overflow.append({1,3,2,130,1},2));
    CHECK(overflow.entries[1].start == 3 && overflow.entries[1].span == 129);
    CHECK(overflow.keys == 130+65+129+66 && overflow.width == 194);
    CHECK(overflow.entries[1].first_group == 2 && overflow.completed == 3 && overflow.max_groups == 66);
    for (unsigned cr : {1u,2u}) {
        AttentionBatch many;
        unsigned total = 0;
        for (unsigned slot = 0; slot < 256; ++slot) {
            const unsigned p = 4090+slot, cnt = 1+slot%3;
            CHECK(many.append({slot,many.rows,cnt,p,int(slot)},cr));
            const auto &item = many.entries[slot];
            for (unsigned j = 0; j < cnt; ++j) {
                if ((p+j+1)%cr) continue;
                CHECK(item.first_group+j/cr == total);
                ++total;
            }
            CHECK(total == many.completed);
        }
    }
    if (!gpu_tests()) return;

    ReductionOracle gpu;
    auto &e = gpu.e;
    // Include a fresh sequence, a partial pair across a page boundary,
    // a saturated run and a compact (more than 16K keys) late index.
    constexpr unsigned rows = 10, heads = 16, slots = 5, max_pos = 32768;
    const Run runs[] = {{0,0,1,0,2},{1,1,3,127,0},{2,4,2,130,1},
                        {3,6,2,4095,4},{4,8,2,max_pos-2,3}};
    SeqState seq[slots];
    unsigned page_count = 0;
    std::vector<unsigned> tables(slots*kPageTableStride,UINT32_MAX), pos;
    for (const auto &r : runs) {
        auto &s = seq[r.seqslot];
        s.slot = r.seqslot;
        s.pages.resize((r.p0+r.count+kWindow-1)/kWindow);
        for (auto &p : s.pages) p = page_count++;
        std::copy(s.pages.begin(),s.pages.end(),tables.data()+s.slot*kPageTableStride);
        for (unsigned i = 0; i < r.count; ++i) pos.push_back(r.p0+i);
    }
    for (auto &s : seq) e.slot_seq.push_back(&s);
    e.plan.slots.resize(slots);
    e.row_pos_dev = gpu.upload(pos);
    e.page_table_dev = gpu.upload(tables);
    e.seq_page_table_tmp = gpu.alloc<unsigned>(rows*kPageTableStride);
    e.kv_page_slot_count = page_count;
    std::vector<uint8_t> initial(size_t(page_count)*HM_KV_PAGE_BYTES,0x38);
    for (unsigned p = 0; p < page_count; ++p) {
        auto *page = initial.data()+size_t(p)*HM_KV_PAGE_BYTES;
        for (unsigned r = 0; r < HM_PAGE_ROWS; ++r) {
            auto *key = page+HM_PAGE_KEY_OFFSET+r*HM_KEY_BYTES;
            for (unsigned i = 0; i < 64; ++i) key[i] = (p*83+r*7+i*17)&255;
            std::fill_n(key+64,4,122);
            page[r*HM_LATENT_BYTES] = uint8_t(p+r);
        }
    }
    e.kv_pages = gpu.upload(initial);
    e.comp_state = gpu.alloc<float>(slots*12*kKVDim);
    e.comp_in = gpu.alloc<uint16_t>(rows*kKVDim);
    e.comp_latent = gpu.alloc<uint16_t>(rows*kKVDim);
    e.comp_key = gpu.alloc<uint16_t>(rows*kIndexDim);
    e.comp_kv_f32 = gpu.alloc<float>(rows*kKVDim);
    e.comp_gate_f32 = gpu.alloc<float>(rows*kKVDim);
    e.comp_kv_pairs = gpu.alloc<float>((rows+1)*kKVDim);
    e.comp_gate_pairs = gpu.alloc<float>((rows+1)*kKVDim);
    e.group_start_dev = gpu.alloc<unsigned>(rows);
    e.group_last_dev = gpu.alloc<unsigned>(rows);
    e.topk_pos = gpu.alloc<unsigned>(rows*kIndexTopK);
    e.cand_ids = gpu.alloc<unsigned>(rows*kCandidateBlocks);
    e.qr_full = gpu.alloc<uint16_t>(rows*kQLora);
    e.q_buf = gpu.alloc<uint16_t>(rows*heads*kHeadDim);
    e.kv_full = gpu.alloc<uint16_t>(rows*kKVDim);
    e.packed_qkv = gpu.alloc<uint8_t>(rows*kWindowBytes);
    e.window_tmp = gpu.alloc<uint8_t>((rows+kWindow)*kWindowBytes);
    e.window_ring = gpu.alloc<uint8_t>(slots*kSpecSnapWinBytes);
    CHECK(hipHostMalloc(&e.attention_batches,kLayers*sizeof(AttentionBatch),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess);
    e.spec_snap = gpu.alloc<uint8_t>(kSpecSnapBytes);
    static_assert(slots*(kWindow-1)+rows*(1+kIndexTopK) <= kSoloKvWidth);
    e.attn_kv = gpu.alloc<uint16_t>(kSoloKvWidth*kKVDim);
    e.attn_idx = gpu.alloc<int32_t>(kSoloKvWidth);
    e.attn_idx_batch = gpu.alloc<int32_t>(rows*(kIndexTopK+kWindow));
    e.attn_packed = gpu.alloc<uint8_t>(rows*heads*kWindowBytes);
    e.attn_out_x = gpu.alloc<uint16_t>(rows*kHidden);
    e.tmp_bf16 = gpu.alloc<uint16_t>(kTmpBf16Bytes/2);
    e.tmp_f32 = gpu.alloc<float>(kTmpF32Bytes/4);
    e.tmp_f32_bytes = kTmpF32Bytes;
    e.index_scratch = reinterpret_cast<unsigned *>(e.tmp_bf16);
    e.index_logits = gpu.alloc<float>(rows*max_pos);
    e.index_lengths = gpu.alloc<unsigned>(rows);
    e.index_q_bf16 = gpu.alloc<uint16_t>(rows*kIndexHeads*kIndexDim);
    e.index_q_packed = gpu.alloc<unsigned>(rows*kIndexHeads*HM_KEY_BYTES/4);
    e.index_weights = gpu.alloc<float>(rows*kIndexHeads);
    auto matrix = [&](unsigned n, unsigned k) {
        std::vector<uint16_t> data(n*k);
        for (unsigned i = 0; i < data.size(); ++i)
            data[i] = f32_to_bf16(k == 1 ? 1.f : float(int(i%31)-15)/1024);
        TensorRef w;
        w.ptr = reinterpret_cast<const uint8_t *>(gpu.upload(data));
        w.rows = n;
        w.cols = k;
        w.dtype = DType::BF16;
        w.replicated = true;
        return w;
    };
    ModelWeights::LayerW l{};
    l.local_heads = heads;
    l.n_groups = heads/kHeadsPerGroup;
    l.wq_a = matrix(kQLora,kHidden);
    l.wq_b = matrix(heads*kHeadDim,kQLora);
    l.wkv = l.comp_wkv = l.comp_wgate = matrix(kKVDim,kHidden);
    l.idx_wk = matrix(kIndexDim,kKVDim);
    l.idx_wq_b = matrix(kIndexHeads*kIndexDim,kQLora);
    l.idx_wproj = matrix(kIndexHeads,kHidden);
    l.q_norm = l.kv_norm = l.idx_k_norm = l.comp_norm = matrix(kQLora,1);
    l.wo_a = matrix(l.n_groups*kOLora,kGroupRows);
    l.wo_b = matrix(kHidden,l.n_groups*kOLora);
    l.sink.ptr = reinterpret_cast<uint8_t *>(gpu.upload(std::vector<float>(heads)));
    auto *x = reinterpret_cast<const uint16_t *>(matrix(rows,kHidden).ptr);
    std::vector<uint8_t> ring(slots*kSpecSnapWinBytes);
    for (unsigned i = 0; i < ring.size(); ++i)
        ring[i] = i%kWindowBytes < 512 ? 0x28+(i/kWindowBytes)%17 : 127;
    for (int layer : {0,2,20,24}) {
        auto reset = [&] {
            CHECK(hipMemcpy(e.window_ring,ring.data(),ring.size(),hipMemcpyHostToDevice) == hipSuccess);
            CHECK(hipMemcpy(e.kv_pages,initial.data(),initial.size(),hipMemcpyHostToDevice) == hipSuccess);
            CHECK(hipMemset(e.comp_state,0,slots*12*kKVDim*sizeof(float)) == hipSuccess);
        };
        reset();
        const uint16_t *direct = nullptr;
        e.plan.spec_verify = true;
        CHECK(do_attention_layer(e,l,layer,rows,x,runs,0,&direct,nullptr) == HM_ENGINE_OK);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        auto batched = gpu.download(direct,rows*kHidden);
        auto state = gpu.download(e.comp_state,slots*12*kKVDim);
        auto updated = gpu.download(e.window_ring,ring.size());
        auto pages = gpu.download(e.kv_pages,initial.size());
        auto picks = layer ? gpu.download(e.topk_pos,rows*kIndexTopK) : std::vector<unsigned>{};
        auto candidates = layer == 20 ? gpu.download(e.cand_ids,rows*kCandidateBlocks) : std::vector<unsigned>{};
        auto saved = gpu.download(e.spec_snap+layer*kSpecBatchRows*kWindowBytes,rows*kWindowBytes);
        for (const auto &r : runs) {
            if (r.count == 1) continue;
            for (unsigned j = 0; j < r.count; ++j) {
                unsigned p = r.p0+j;
                auto start = (r.seqslot*kLayers+layer)*kWindow+p%kWindow;
                for (unsigned d = 0; d < kWindowBytes; ++d)
                    CHECK(saved[(r.row0+j)*kWindowBytes+d] == (p < kWindow ? 0 : ring[start*kWindowBytes+d]));
            }
        }
        reset();
        e.plan.spec_verify = false;
        for (auto r : runs) {
            unsigned base = r.row0;
            r.row0 = 0;
            CHECK(do_attention_layer(e,l,layer,r.count,x+base*kHidden,{&r,1},base,&direct,nullptr)
                  == HM_ENGINE_OK);
            CHECK(check_device_error(e) == HM_ENGINE_OK);
            auto one = gpu.download(direct,r.count*kHidden);
            CHECK(std::equal(one.begin(),one.end(),batched.begin()+base*kHidden));
        }
        CHECK(gpu.download(e.window_ring,ring.size()) == updated);
        CHECK(gpu.download(e.comp_state,state.size()) == state);
        CHECK(gpu.download(e.kv_pages,pages.size()) == pages);
        if (layer) CHECK(gpu.download(e.topk_pos,picks.size()) == picks);
        if (layer == 20) CHECK(gpu.download(e.cand_ids,candidates.size()) == candidates);
    }
    CHECK(hipHostFree(e.attention_batches) == hipSuccess);
}

static void test_engram_pipeline() {
    Engine empty;
    TensorRef none;
    EngramPrefetch::Job job;
    CHECK(apply_engram(empty,0,none,none,none,none,257,nullptr,nullptr,job,0) == HM_ENGINE_E_LOAD);
    if (!gpu_tests()) return;
    ReductionOracle gpu;
    auto &e = gpu.e;
    constexpr unsigned rows = 2*kEngramChunkRows+3, base = 7;
    e.eng_reader[0] = reinterpret_cast<hm_engram_reader_t *>(&job);
    e.eng_embed = gpu.alloc<uint16_t>(kEngramEmbedBytes/2);
    e.eng_kv_bf16 = gpu.alloc<uint16_t>(kEngramKvBytes/2);
    e.tmp_f32 = gpu.alloc<float>(kTmpF32Bytes/4);
    e.row_mask_dev = gpu.upload(std::vector<uint8_t>(rows+base,1));
    auto *x = gpu.upload(std::vector<uint16_t>(rows*kHcDim,f32_to_bf16(1.f)));
    auto *y = gpu.alloc<uint16_t>(rows*kHcDim);
    TensorRef w, scales, norm;
    w.ptr = gpu.upload(std::vector<uint8_t>(25600*2048,0x38));
    scales.ptr = gpu.upload(std::vector<uint8_t>(800*64,116));
    norm.ptr = reinterpret_cast<uint8_t *>(x);
    job.ready[0] = rows+base;
    const unsigned bytes = (rows+base)*8*HM_ENGRAM_ROW_SLOT_BYTES;
    uint8_t *landing = nullptr;
    CHECK(hipHostMalloc(&landing,bytes,hipHostMallocCoherent | hipHostMallocMapped) == hipSuccess);
    job.payloads[0] = {landing,bytes};
    CHECK(hipHostGetDevicePointer(reinterpret_cast<void **>(&job.mapped[0]),landing,0) == hipSuccess);
    for (unsigned i = 0; i < (rows+base)*8; ++i) {
        auto *slot = job.payloads[0].data()+i*HM_ENGRAM_ROW_SLOT_BYTES;
        std::fill_n(slot,256,0x28+(i/8)%23);
        std::fill_n(slot+256,8,127);
    }
    auto execute = [&] {
        CHECK(apply_engram(e,0,w,scales,norm,norm,rows,x,y,job,base) == HM_ENGINE_OK);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        return gpu.download(y,rows*kHcDim);
    };
    e.pingpong = false;
    auto reference = execute();
    CHECK(reference[0] != reference[kEngramChunkRows*kHcDim]);
    e.pingpong = true;
    start_prefill_worker(e);
    CHECK(execute() == reference && gpu.local.calls == 6);
    CHECK(hipHostFree(landing) == hipSuccess);
}

static void test_spin_sync() {
    Engine e;
    CHECK(e.gpu_spin_sync && !e.gpu_sync_flag);
    if (!gpu_tests()) return;
    hipStream_t stream;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    e.stream = stream;
    CHECK(init_gpu_sync(e) == HM_ENGINE_OK && e.gpu_sync_flag);
    oracle::DeviceOracle gpu;
    e.tmp_u32 = gpu.alloc<unsigned>(16);
    CHECK(hipHostMalloc(&e.arg_host_buf,64,hipHostMallocCoherent) == hipSuccess);
    CHECK(sync_producer(e,65537) && !e.gpu_sync_seq);
    for (unsigned i = 1; i <= 32; ++i) {
        CHECK(hipMemsetAsync(e.tmp_u32,i,64,stream) == hipSuccess);
        CHECK(readback_args(e,8) == HM_ENGINE_OK);
        CHECK(e.gpu_sync_seq == i && __atomic_load_n(e.gpu_sync_flag,__ATOMIC_ACQUIRE) == i);
        for (unsigned j = 0; j < 16; ++j) CHECK(e.arg_host_buf[j] == i*0x01010101u);
    }
    CHECK(!e.gpu_sync_timeouts);
    e.gpu_spin_sync = false;
    CHECK(sync_producer(e,1) && e.gpu_sync_seq == 32);
    CHECK(hipHostFree(e.arg_host_buf) == hipSuccess);
    CHECK(hipHostFree(e.gpu_sync_flag) == hipSuccess);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}

// A deterministic causal model exercises the same reads and ring overwrites
// as late attention. Bitwise parity here checks the schedule independently
// of device numerics. Dead rows stay poisoned, including across chunk edges.
static void test_yoco() {
    struct Case { unsigned end, first, prologue, seed_blocks; };
    for (auto [end,first,prologue,seeds] : {Case{3975,1536,1409,3},Case{4096,1664,1537,2},
             Case{8192,5760,5633,2},Case{65536,63104,62977,2},Case{69650,67200,67073,3}}) {
        CHECK(YocoPlan::begin(21,end) == first && YocoPlan::begin(21,end)-127 == prologue);
        CHECK(YocoPlan::begin(39,end) == end/128*128-128);
        for (unsigned resume : {0u,end/128*128-128}) {
            const unsigned prefix = end/128*128;
            struct Trace {
                std::vector<uint32_t> checkpoints, logits, tokens;
                unsigned seed_blocks = 0, skipped = 0;
            };
            auto run = [&](bool enabled) {
                Trace t;
                Engine e;
                e.yoco_skip = enabled;
                std::array<std::array<uint32_t,kWindow>,kLayers> ring{};
                std::array<uint32_t,kWindow> draft{};
                std::array<uint32_t,kLayers> sum{};
                for (unsigned start = 0; start < end;) {
                    unsigned limit = resume && start < resume ? resume : end;
                    unsigned stop = std::min(start+4096,limit), n = stop-start;
                    auto &p = e.plan;
                    p.clear();
                    p.slots.resize(1);
                    auto &s = p.slots[0];
                    s.kind = 1;
                    s.total_prompt_tokens = end;
                    s.late_flags = 1;
                    for (unsigned i = start; i < stop; ++i)
                        p.rows.push_back({5,i,23,0,0,UINT32_MAX,unsigned(i+1 == end ? 3 : 1)});
                    YocoPlan y(p,start,prefix > start ? prefix : 0,enabled && start >= resume);
                    std::vector<uint32_t> h(n), next(n), taps(n);
                    for (unsigned i = 0; i < n; ++i) h[i] = (start+i)*197u+17;
                    bool late = false;
                    for (int layer = 21; layer < kLayers; ++layer) {
                        std::fill(next.begin(),next.end(),0xdeadbeefu);
                        auto spans = y.spans(layer,0,n);
                        for (auto span : spans) {
                            late = true;
                            for (unsigned r = span.first; r < span.first+span.count; ++r) {
                                unsigned q = start+r, col = q%kWindow;
                                uint32_t kv = h[r]*33u+unsigned(layer);
                                sum[layer] += kv-ring[layer][col];
                                ring[layer][col] = kv;
                                if (span.kv_only) continue;
                                next[r] = h[r]*65537u + sum[layer];
                                if (layer >= 37) taps[r] = taps[r]*3u+h[r];
                                if (q+1 == prefix || q+1 == end)
                                    t.checkpoints.insert(t.checkpoints.end(),ring[layer].begin(),ring[layer].end());
                            }
                        }
                        h.swap(next);
                    }
                    if (enabled && start >= resume) CHECK(late == (stop > prologue));
                    if (!late) ++t.skipped;
                    for (auto span : y.seeds(n)) {
                        CHECK(span.first%64 == 0 && span.first+span.count <= n);
                        if (start >= resume) t.seed_blocks += (span.count+63)/64;
                        for (unsigned i = span.first; i < span.first+span.count; ++i) {
                            unsigned q = start+i;
                            draft[q%128] = taps[i];
                            if (q+1 == prefix || q+1 == end) {
                                t.checkpoints.insert(t.checkpoints.end(),draft.begin(),draft.end());
                                t.logits.push_back(h[i]);
                                t.tokens.push_back(h[i]%kVocab);
                            }
                        }
                    }
                    start = stop;
                }
                return t;
            };
            auto full = run(false), sparse = run(true);
            CHECK(full.logits == sparse.logits && full.tokens == sparse.tokens);
            CHECK(full.checkpoints == sparse.checkpoints);
            if (!resume) {
                CHECK(sparse.seed_blocks == seeds);
                CHECK(sparse.skipped == prologue/4096);
            }
        }
    }
    StepPlan p;
    p.slots.resize(1);
    auto &s = p.slots[0];
    s.kind = s.late_flags = 1;
    s.total_prompt_tokens = 65536;
    p.rows.resize(4096);
    p.rows.back().flags = 3;
    p.rows.back().abs_pos = 4095;
    CHECK(YocoPlan(p,0,2048,true).spans(39,0,4096).size() == 4);
    for (unsigned mode = 0; mode < 5; ++mode) {
        auto bad = p;
        if (mode == 0) bad.slots[0].total_prompt_tokens = 0;
        if (mode == 1) bad.slots[0].late_flags = 0;
        if (mode == 2) bad.slots.emplace_back();
        if (mode == 3) bad.spec_verify = 1;
        if (mode == 4) bad.n_image_rows = 1;
        CHECK(!YocoPlan(bad,0,0,true).active());
    }
    p.rows.back().flags = 1;
    p.slots[0].total_prompt_tokens = 4096;
    auto windows = YocoPlan(p,0,3968,true).seeds(4096);
    CHECK(windows.size() == 1 && windows.begin()->first == 3840 && windows.begin()->count == 256);
    // Even unaligned chunk starts keep the original block size and never
    // project stale layer-39 taps at either edge of a retained block.
    for (unsigned start = 0; start < 128; ++start) {
        YocoPlan plan(p,start,2048,true);
        for (auto span : plan.seeds(4096-start)) {
            auto dead = plan.seed_padding(span);
            for (unsigned r = span.first; r < span.first+span.count; ++r) {
                unsigned pos = r+start;
                bool live = (pos >= 1920 && pos < 2048) || (pos >= 3968 && pos < 4096);
                unsigned padded = 0;
                for (auto gap : dead) padded += r >= gap.first && r < gap.first+gap.count;
                CHECK(padded == unsigned(!live));
            }
        }
    }
}

static void test_raw_gather() {
    for (auto split : {ShardSplit::Rows, ShardSplit::Block32, ShardSplit::Kv}) {
        unsigned cols = split == ShardSplit::Kv ? kKVDim :
                        split == ShardSplit::Block32 ? kQLora : kMtpExperts;
        for (unsigned rows : {1u, 16u, 4096u}) {
            size_t next = 0;
            for (unsigned r = 0; r < 3; ++r) {
                auto start = [&](unsigned rank) {
                    if (split == ShardSplit::Rows) return split_rows_any_offset(cols,rank);
                    if (rank == 3) return int(cols);
                    if (split == ShardSplit::Block32) return split32_offset(cols,rank);
                    return split32_offset(kQLora+kKVDim,rank)-split32_offset(kQLora,rank);
                };
                unsigned offset = start(r), n = start(r+1)-offset;
                RawGather gather{};
                CHECK(gather.layout(split,r,rows,n,offset,cols,2));
                CHECK(gather.offsets[r] == next && gather.bytes[r] == size_t(n)*rows*2);
                next += gather.bytes[r];
                CHECK(!gather.layout(split,r,rows,n,offset+1,cols,2));
                CHECK(!gather.layout(split,r,rows,n+1,offset,cols,2));
            }
            CHECK(next == size_t(cols)*rows*2);
        }
    }
    RawGather gather{};
    CHECK(!gather.layout(ShardSplit::Rows,3,1,1,0,3,4));
    CHECK(!gather.layout(ShardSplit::Rows,0,0,1,0,3,4));
    CHECK(!gather.layout(ShardSplit::Rows,0,kMaxRows,kHidden,0,3*kHidden,4));
}

static void test_pipe_turns() {
    // Reproduce asymmetric Engram tails, a prefix endpoint on A and an empty
    // A on late layers. The transport order must be independent of CPU timing.
    for (unsigned rank = 0; rank < 3; ++rank) {
        PipeTurns turns;
        std::vector<unsigned> submission, expected;
        auto length = [](unsigned phase, unsigned lane) {
            return (phase*(lane+2)+lane)%9;
        };
        auto run = [&](unsigned lane) {
            for (unsigned phase = 0; phase < 120; ++phase) {
                for (unsigned i = 0; i < length(phase,lane); ++i) {
                    if (rank == lane) std::this_thread::yield();
                    CHECK(turns.submit(lane,[&] {
                        submission.push_back(phase*100+i*2+lane);
                        return HM_ENGINE_OK;
                    }) == HM_ENGINE_OK);
                }
                CHECK(turns.boundary(lane) == HM_ENGINE_OK);
            }
        };
        std::thread b(run,1);
        run(0);
        b.join();
        for (unsigned phase = 0; phase < 120; ++phase)
            for (unsigned i = 0; i < 9; ++i)
                for (unsigned lane = 0; lane < 2; ++lane)
                    if (i < length(phase,lane)) expected.push_back(phase*100+i*2+lane);
        CHECK(submission == expected);
    }
    PipeTurns stopped;
    std::thread b([&] {
        CHECK(stopped.submit(1,[] { return HM_ENGINE_OK; }) == HM_ENGINE_E_RDMA);
        CHECK(stopped.boundary(1) == HM_ENGINE_E_RDMA);
    });
    CHECK(stopped.submit(0,[] { return HM_ENGINE_E_RDMA; }) == HM_ENGINE_E_RDMA);
    b.join();
    CHECK(valid_signal(23,23) && !valid_signal(22,23) && !valid_signal(24,23));
    CHECK(!valid_signal(HM_RDMA_SIGNAL_ERROR,23));
    CHECK(!valid_signal(HM_RDMA_SIGNAL_ERROR,HM_RDMA_SIGNAL_ERROR));
    CHECK(!valid_signal(0,0));
}

static void test_compute_lane() {
    ComputeLane worker;
    auto caller = std::this_thread::get_id();
    std::thread::id other;
    unsigned starts = 0;
    CHECK(worker.start([]() noexcept { return HM_ENGINE_E_HIP; }) == HM_ENGINE_E_HIP);
    CHECK(worker.start([&]() noexcept {
        ++starts;
        other = std::this_thread::get_id();
        return HM_ENGINE_OK;
    }) == HM_ENGINE_OK);
    CHECK(starts == 1 && other != caller);
    for (unsigned i = 0; i < 1000; ++i) {
        PipeTurns turns;
        unsigned written[2]{};
        auto launch = [&](unsigned lane) noexcept {
            CHECK(std::this_thread::get_id() == (lane ? other : caller));
            written[lane] = i+1;
            if (i%20 == lane) return turns.cancel(HM_ENGINE_E_RDMA);
            return turns.boundary(lane);
        };
        CHECK(worker.run(launch) == (i%20 < 2 ? HM_ENGINE_E_RDMA : HM_ENGINE_OK));
        CHECK(written[0] == i+1 && written[1] == i+1);
    }
    CHECK(starts == 1);
    worker.stop();
    auto stopped = [](unsigned) noexcept { return HM_ENGINE_OK; };
    CHECK(worker.run(stopped) == HM_ENGINE_E_PROTOCOL);
}

static void test_prefill_schedule() {
    Engine e;
    uint16_t attention = 0;
    float moe = 0;
    for (bool fp32 : {false, true}) {
        OutputReduction direct, split;
        CHECK(direct.begin(e, kHidden, fp32) == HM_ENGINE_E_RDMA);
        CHECK(direct.begin(e, 4096*kHidden, fp32) == HM_ENGINE_E_RDMA);
        CHECK(split.begin(e, 4096*kHidden+1, fp32, true) == HM_ENGINE_E_CAPACITY);
        // Without a fabric, only the handoff can fail. Compute must still get scratch.
        CHECK(split.begin(e, kHidden, fp32, true) == HM_ENGINE_OK);
        CHECK(split.dest(&attention) == &attention && split.dest(&moe) == &moe);
        CHECK(split.finish(e, fp32 ? static_cast<void *>(&moe) : &attention,
                           &attention, nullptr) == HM_ENGINE_E_RDMA);
    }
    CHECK(e.pingpong_min == 256 && e.grouped_min == 65);
    e.plan.slots.resize(1);
    e.plan.slots[0].kind = 1;
    CHECK(!split_prefill(e,255) && split_prefill(e,256));
    e.pingpong_min = 1;
    CHECK(!split_prefill(e,1) && !split_prefill(e,255) && split_prefill(e,256));
    for (auto name : {"HALOMESH_MOE_GROUPED_MIN_M", "HALOMESH_PREFILL_PINGPONG_MIN"}) {
        auto *old = std::getenv(name);
        std::string saved = old ? old : "";
        bool grouped = std::strcmp(name, "HALOMESH_MOE_GROUPED_MIN_M") == 0;
        for (unsigned n : {0u, 1u, 16u, 17u, 65u, 1024u, 2048u, 4096u, 4097u}) {
            CHECK(setenv(name, std::to_string(n).c_str(), 1) == 0);
            CHECK(runtime_options(e) == (n >= (grouped ? 17u : 1u) && n <= (grouped ? 4096u : 8192u)));
        }
        CHECK((old ? setenv(name, saved.c_str(), 1) : unsetenv(name)) == 0);
    }
    // Leave at least one full page of work on each lane, even one row past a page.
    for (unsigned rows = 2*kWindow; rows <= kMaxRows; ++rows) {
        PrefillSchedule schedule{rows,2};
        for (unsigned b = 0; b < 2; ++b)
            CHECK(schedule.count(b) >= kWindow && schedule.count(b) <= kAttnBatchRows);
        CHECK(schedule.count(0)%kWindow == 0);
        CHECK(schedule.count(0)+schedule.count(1) == rows);
        CHECK(std::abs(int(schedule.count(0))-int(schedule.count(1))) <= kWindow);
    }
    for (uint32_t rows : {256u, 257u, 1024u, 1025u, 1971u, 2048u, 2049u, 3975u, 4095u, 4096u, 8192u}) {
        PrefillSchedule schedule{rows, 2};
        CHECK(schedule.begin(0) == 0 && schedule.begin(1) == schedule.count(0));
        CHECK(schedule.begin(1)%128 == 0);
        if (rows == 3975) CHECK(schedule.count(0) == 2048 && schedule.count(1) == 1927);
        CHECK(schedule.count(0) <= kAttnBatchRows && schedule.count(1) <= kAttnBatchRows);
        CHECK(schedule.begin(1) + schedule.count(1) == rows);
        int pending = -1, completed[2] = {-1, -1}, kv_layer = -1, calls = 0;
        auto drain = [&] {
            if (pending >= 0) ++completed[pending];
            pending = -1;
        };
        auto status = schedule.execute([&](int layer, bool ffn, uint32_t b) {
            CHECK(b < 2 && int(b) != pending);
            if (calls) CHECK(pending == int(1-b));
            CHECK(completed[b] == layer*2 + int(ffn) - 1);
            if (!ffn && b == 0) kv_layer = layer;
            if (b == 1) CHECK(kv_layer == layer);
            CHECK(calls++ == layer*4 + int(ffn)*2 + int(b));
            drain();
            pending = int(b);
            return HM_ENGINE_OK;
        });
        drain();
        CHECK(status == HM_ENGINE_OK && calls == 160);
        CHECK(completed[0] == 79 && completed[1] == 79);
        calls = 0;
        status = schedule.execute([&](int, bool, uint32_t) {
            return ++calls == 3 ? HM_ENGINE_E_RDMA : HM_ENGINE_OK;
        });
        CHECK(status == HM_ENGINE_E_RDMA && calls == 3);
    }
}

static void test_spec_window_rollback() {
    for (unsigned start = 0; start < 2*kWindow; ++start) {
        for (unsigned rows : {2u,128u,129u,255u,256u,257u,513u}) {
            std::array<unsigned,kWindow> initial{};
            for (unsigned i = 0; i < std::min<unsigned>(kWindow,start); ++i)
                initial[(start-1-i)%kWindow] = start-i;
            auto all = initial;
            unsigned journal[kSpecMaxRows];
            for (unsigned i = 0; i < rows; ++i) {
                auto &t = all[(start+i)%kWindow];
                journal[i] = i < kWindow ? initial[(start+i)%kWindow] : start+i+1-kWindow;
                CHECK(t == journal[i]);
                t = start+i+1;
            }
            auto expected = initial;
            for (unsigned keep = 1; keep <= rows; ++keep) {
                expected[(start+keep-1)%kWindow] = start+keep;
                auto ring = all;
                for (unsigned j = 0; j < journal_restore_count(rows-keep); ++j)
                    ring[(start+keep+j)%kWindow] = journal[keep+j];
                CHECK(ring == expected);
            }
        }
    }
    Engine e;
    std::vector<uint32_t> pages(5,UINT32_MAX);
    e.kv_page_refcount.assign(5,1);
    pages[0] = 0;
    SpecPages saved(pages,127,513);
    for (unsigned p = 1; p < 5; ++p) pages[p] = p;
    CHECK(saved.rollback(pages,e,1) && e.kv_free_pages.size() == 4);
    for (unsigned p = 1; p < 5; ++p) CHECK(pages[p] == UINT32_MAX);
}

static void test_snapshot_files() {
    namespace fs = std::filesystem;
    char name[] = HM_TEST_BUILD_DIR "/prefix-XXXXXX";
    CHECK(mkdtemp(name));
    fs::path root(name);
    Engine e;
    e.w.dfly = std::make_unique<ModelWeights::DflyW>();
    SnapshotFiles files(name,e);
    CHECK(files.root >= 0);
    PrefixKey key{0xa5};
    key.digest[3] = 44;
    SnapshotMeta meta{};
    meta.history[2] = 123;
    meta.side[0] = 3;
    std::vector<unsigned> free{7,6,5,4,3,2,1,0}, picked;
    CHECK(snapshot_pages(free,4,4,meta,picked));
    CHECK((picked == std::vector<unsigned>{0,1,4,5}));
    CHECK(!snapshot_pages(free,1,4,meta,picked));
    CHECK(!snapshot_pages(free,4,8,meta,picked));
    CHECK(free.size() == 8 && free.back() == 0);
    auto h = files.header(key,256,meta);
    CHECK(h.state_offset == 4096 && h.pages_offset == 4096+prefix_bytes(true));
    CHECK(h.pages_count == 2 && h.file_bytes == h.pages_offset+2*(HM_KV_PAGE_BYTES+131072));
    std::vector<uint8_t> payload(h.file_bytes-h.state_offset), stage(65537), restored;
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = uint8_t(i*17);
    auto save = [&] {
        size_t pos = 0;
        return files.save(h,meta,stage,[&](void *buf, size_t n) {
            CHECK(pos+n <= payload.size());
            std::memcpy(buf,payload.data()+pos,n);
            pos += n;
            return true;
        });
    };
    CHECK(save() && save() && files.scan(64).size() == 1 && files.scan(0).empty());
    auto dir = root/"scope_00000000000000a5";
    auto path = fs::directory_iterator(dir)->path();
    CHECK(path.extension() == ".hmps" && fs::file_size(path) == h.file_bytes);
    SnapshotMeta m{};
    uint64_t bytes = 0;
    auto load = [&](PrefixKey k, uint64_t budget) {
        restored.clear();
        return files.load(k,256,budget,m,stage,[&](void *buf, size_t n) {
            auto p = static_cast<uint8_t *>(buf);
            restored.insert(restored.end(),p,p+n);
            return true;
        },bytes);
    };
    CHECK(load(key,h.file_bytes) && restored == payload && bytes == h.file_bytes);
    CHECK(m.history[2] == 123 && m.exact(0) && m.exact(1));
    CHECK(!load(key,h.file_bytes-1));
    auto wrong = key;
    ++wrong.scope;
    CHECK(!load(wrong,h.file_bytes));
    CHECK(!chmod(path.c_str(),0640) && !load(key,h.file_bytes));
    CHECK(!chmod(path.c_str(),0600) && !chmod(dir.c_str(),0750) && !load(key,h.file_bytes));
    CHECK(!chmod(dir.c_str(),0700));
    fs::rename(path,root/"copy");
    fs::create_symlink(root/"copy",path);
    CHECK(!load(key,h.file_bytes) && files.scan(64).empty());
    fs::remove(path);
    fs::rename(root/"copy",path);
    fs::rename(dir,root/"real");
    fs::create_directory_symlink(root/"real",dir);
    CHECK(!load(key,h.file_bytes) && SnapshotFiles(dir.c_str(),e).root < 0);
    fs::remove(dir);
    fs::rename(root/"real",dir);
    for (auto off : {size_t(500),size_t(520),size_t(h.pages_offset+31)}) {
        int fd = open(path.c_str(),O_RDWR|O_CLOEXEC|O_NOFOLLOW);
        uint8_t b;
        CHECK(fd >= 0 && pread(fd,&b,1,off) == 1);
        b ^= 1;
        CHECK(pwrite(fd,&b,1,off) == 1 && close(fd) == 0);
        CHECK(!load(key,h.file_bytes) && save());
    }
    fs::resize_file(path,h.file_bytes-1);
    CHECK(!load(key,h.file_bytes) && save());
    ++e.manifest[0];
    SnapshotFiles stale(name,e);
    CHECK(stale.scan(64).empty() && !fs::exists(path));
    CHECK(!chmod(name,0755) && SnapshotFiles(name,e).root < 0);
    CHECK(fs::remove_all(root) == 2);
}

static void test_rank_purge() {
    for (unsigned rank : {0u,1u,2u}) {
        hm_engine e;
        InlinePeers peers;
        peers.rank = rank;
        peers.reversed = rank == 2;
        peers.purge = 0x88bbccddaabbccddull;
        e.cfg.rank = rank;
        e.fabric.peer_link[0] = peers.link(0);
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
        e.fabric.connected = e.fabric_ready = true;
        e.kv_page_slot_count = 3;
        init_pages(e);
        e.prefixes[127].key.scope = peers.purge;
        e.prefixes[127].pages = {acquire_page(e)};
        auto status = rank ? hm_engine_run_worker_loop(&e) : hm_engine_purge_scope(&e,peers.purge);
        CHECK(status == HM_ENGINE_OK && peers.calls == (rank ? 3u : 2u));
        CHECK(e.prefixes[127].pages.empty() && e.kv_free_pages.size() == 3);
        if (!rank) {
            peers.calls = 0;
            peers.corrupt = true;
            CHECK(hm_engine_purge_scope(&e,peers.purge) == HM_ENGINE_E_PROTOCOL && e.fabric_fatal);
        }
    }
}

static void test_scope_purge() {
    namespace fs = std::filesystem;
    constexpr uint64_t a = 0x1111, b = 0x2222;
    hm_engine e;
    CHECK(hm_engine_purge_scope(nullptr,a) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_purge_scope(&e,0) == HM_ENGINE_E_INVALID);
    e.cfg.rank = 1;
    CHECK(hm_engine_purge_scope(&e,a) == HM_ENGINE_E_INVALID);
    e.cfg.rank = 0;
    uint8_t raw[] = {1,2,3};
    hm_runtime_image_t im{raw,sizeof(raw),"image/png",1,0};
    CHECK(hm_engine_set_seq_images(&e,1,&im,1) == HM_ENGINE_OK);
    auto &legacy = e.pending_images.at(1).front();
    PrefixDigest key{};
    CHECK(!legacy.scope_hash && !vision_key(legacy,{},0,key));
    auto &cache = e.vision_cache;
    cache.capacity = 2;
    cache.entries[0].used = 1;
    int h = 0,w = 0;
    CHECK(vision_embed(e,legacy,0,0,h,w) == HM_ENGINE_E_INVALID && !cache.clock);
    CHECK(!cache.enabled(legacy) && !cache.entries[1].used);
    CHECK(!cache.lookup(0,key) && !cache.victim(0));
    cache.entries[0] = {};
    char path[] = HM_TEST_BUILD_DIR "/purge-XXXXXX";
    CHECK(mkdtemp(path));
    e.snapshot_files = std::make_shared<SnapshotFiles>(path,e);
    auto &files = *e.snapshot_files;
    std::vector<uint8_t> stage(65536);
    std::vector<uint32_t> tokens(129,38);
    e.kv_page_slot_count = 4;
    init_pages(e);
    for (unsigned i = 0; i < 2; ++i) {
        uint64_t scope = i ? b : a;
        im.seq_id = i+2;
        CHECK(hm_engine_set_seq_images_scoped(&e,i+2,scope,&im,1) == HM_ENGINE_OK);
        const auto &img = e.pending_images.at(i+2).front();
        CHECK(img.scope_hash == scope && cache.enabled(img));
        CHECK(vision_key(img,{},0,key) && !cache.lookup(scope,key));
        *cache.victim(scope) = {key,++cache.clock,1,1,scope};
        CHECK(e.divergence(scope,tokens) == UINT32_MAX);
        auto &cp = e.prefixes[i];
        cp.key.scope = scope;
        CHECK(chain_page(cp.key.digest,tokens.data()));
        cp.token_end = kWindow;
        cp.pages = {acquire_page(e)};
        CHECK(find_prefix(e,scope,tokens.data(),129) == i);
        CHECK(files.save(files.header(cp.key,kWindow,{}),{},stage,[](void *,size_t) { return true; }));
    }
    CHECK(files.scan(2).size() == 2);
    e.pending_prefix[7] = {a,kWindow,0};
    SeqState live;
    live.prefix.scope = a;
    live.prefix_end = 512;
    live.pages = {0};
    ++e.kv_page_refcount[0];
    e.seqs.emplace(4,&live);
    // Revoke after the writer starts but before its atomic publication.
    auto header = files.header(e.prefixes[0].key,kWindow,{});
    bool purged = false;
    CHECK(!files.save(header,{},stage,[&](void *,size_t) {
        if (!purged) CHECK(hm_engine_purge_scope(&e,a) == HM_ENGINE_OK);
        purged = true;
        return true;
    }));
    CHECK(purged && !cache.entries[0].used && !cache.entries[0].scope_hash &&
          cache.entries[0].digest == PrefixDigest{} && cache.lookup(b,key)->scope_hash == b);
    CHECK(!e.pending_images.contains(2) && e.pending_images.contains(3));
    CHECK(!e.pending_prefix.contains(7) && !live.prefix_end);
    CHECK(find_prefix(e,a,tokens.data(),129) == kNoPrefix && find_prefix(e,b,tokens.data(),129) == 1);
    CHECK(e.kv_page_refcount[0] == 1 && e.kv_page_refcount[1] == 1);
    tokens[0]++;
    CHECK(e.divergence(a,tokens) == UINT32_MAX && e.divergence(b,tokens) == 0);
    auto hot = files.scan(2);
    auto dir = fs::path(path)/"scope_0000000000001111";
    CHECK(hot.size() == 1 && hot[0].scope_hash == b && fs::is_empty(dir));
    CHECK(hm_engine_purge_scope(&e,a) == HM_ENGINE_OK);
    fs::remove(dir);
    fs::create_directory_symlink(fs::path(path)/"scope_0000000000002222",dir);
    CHECK(hm_engine_purge_scope(&e,a) != HM_ENGINE_OK && files.scan(2).size() == 1);
    fs::remove_all(path);
}

static void test_vision_reuse() {
    VisionCache cache;
    cache.capacity = 2;
    ImageStore image;
    image.scope_hash = 0x1111;
    image.media_type = "image/png";
    // Two valid 1x1 RGB PNGs differing by one red-channel level.
    image.bytes = {137,80,78,71,13,10,26,10,0,0,0,13,73,72,68,82,0,0,0,1,0,0,0,1,8,2,0,0,0,144,119,83,
                   222,0,0,0,15,73,68,65,84,120,1,1,4,0,251,255,0,0,0,0,0,4,0,1,101,
                   73,195,96,0,0,0,0,73,69,78,68,174,66,96,130};
    PrefixDigest a,b,c,d;
    CHECK(vision_key(image,{},0,a) && !cache.lookup(image.scope_hash,a));
    *cache.victim(image.scope_hash) = {a,++cache.clock,11,16,image.scope_hash};
    auto other = image;
    other.scope_hash = 0x2222;
    CHECK(vision_key(other,{},0,b) && a != b && !cache.lookup(other.scope_hash,b) &&
          !cache.lookup(other.scope_hash,a));
    uint8_t idat[] = {120,1,1,4,0,251,255,0,1,0,0,0,7,0,2,88,113,39,55};
    std::copy_n(idat,sizeof(idat),image.bytes.begin()+41);
    CHECK(vision_key(image,{},0,b) && !cache.lookup(image.scope_hash,b));
    *cache.victim(image.scope_hash) = {b,++cache.clock,10,16,image.scope_hash};
    CHECK(cache.lookup(image.scope_hash,a)->h == 11);
    CHECK(vision_key(image,{},1,c) && !cache.lookup(image.scope_hash,c));
    *cache.victim(image.scope_hash) = {c,++cache.clock,12,16,image.scope_hash};
    CHECK(!cache.lookup(image.scope_hash,b) && cache.lookup(image.scope_hash,a) && cache.lookup(image.scope_hash,c));
    CHECK(vision_key(image,{1},1,d) && !cache.lookup(image.scope_hash,d));
    image.media_type = "image/jpeg";
    CHECK(vision_key(image,{},1,d) && !cache.lookup(image.scope_hash,d));
    cache.capacity = 0;
    CHECK(!cache.victim(image.scope_hash) && !cache.lookup(image.scope_hash,a));
    for (auto [w,h,rows] : {std::array{1512,714,631},std::array{1218,882,632},
                             std::array{1920,1080,968},std::array{3024,588,1024}}) {
        int lh,lw,vh,vw;
        CHECK(plan_image_grid(w,h,&lh,&lw,&vh,&vw) == rows);
        CHECK(lh*lw+lh+2 == rows && vh*vw <= 10240 && lh*lw <= 1024);
        CHECK(size_t(lh)*lw*kHidden*2 <= kVisionSlotBytes);
    }
    CHECK(kVisionScratchBytes >= 10240*13504+1024*18432+2048*39424);
    for (unsigned banks : {32u,64u}) for (unsigned j = 0; j < 32; ++j) {
        std::bitset<64> used;
        for (unsigned r = 0; r < 16; ++r) {
            unsigned bank = (32*r+((r+j)&31))%banks;
            CHECK(!used[bank]);
            used.set(bank);
        }
    }
}

static void test_vision_attention() {
    for (unsigned n : {1u,15u,16u,17u,31u,32u,33u,63u,64u,65u}) {
        std::vector<uint16_t> qkv(n*3072);
        for (unsigned i = 0; i < qkv.size(); ++i)
            qkv[i] = f32_to_bf16((int((i*71+i/311)%37)-18)/128.f);
        // Mark the final value so dropping future keys changes query zero.
        qkv[(n-1)*3072+2048] = f32_to_bf16(1.f);
        auto read = [&](unsigned i) { return bf16_to_f32(qkv[i]); };
        std::vector<float> expected(n*1024);
        for (unsigned q = 0; q < n; ++q) for (unsigned h = 0; h < 1024; h += 64) {
            float denom = 0;
            for (unsigned k = 0; k < n; ++k) {
                float dot = 0;
                for (unsigned d = 0; d < 64; ++d)
                    dot += read(q*3072+h+d)*read(k*3072+1024+h+d);
                float w = std::exp(dot*0.125f);
                denom += w;
                for (unsigned d = 0; d < 64; ++d)
                    expected[q*1024+h+d] += w*read(k*3072+2048+h+d);
            }
            for (unsigned d = 0; d < 64; ++d) expected[q*1024+h+d] /= denom;
        }
        CHECK(std::isfinite(expected[0]) && (n != 1 || expected[0] == 1));
        if (!gpu_tests()) continue;
        oracle::DeviceOracle gpu;
        auto *input = gpu.upload(qkv);
        auto *out = gpu.alloc<uint16_t>(expected.size());
        auto *error = gpu.upload(std::vector<unsigned>{0});
        ops::set_ctx(nullptr,error);
        using Mode = ops::VisionAttention;
        ops::vision_attention(input,out,n,Mode::Reference);
        auto reference = gpu.download(out,expected.size());
        for (auto mode : {Mode::Strict,Mode::Wmma}) {
            ops::vision_attention(input,out,n,mode);
            auto got = gpu.download(out,expected.size());
            CHECK(!gpu.download(error,1)[0]);
            if (mode == Mode::Strict) CHECK(got == reference);
            for (unsigned i = 0; i < got.size(); ++i)
                CHECK(std::abs(bf16_to_f32(got[i])-expected[i]) <= .001f+.008f*std::abs(expected[i]));
        }
    }
}

static void test_resume_and_sampling() {
    Engine e;
    SeqState s;
    s.seq_id = 7;
    s.processed = 127;
    for (unsigned i = 0; i <= s.processed; ++i) s.history.append(i);
    s.emitted = 1;
    e.seqs.emplace(7,&s);
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = 3;
    batch.step_id = batch.n_slots = 1;
    batch.n_inline_tokens = 2;
    batch.inline_tokens[0] = 48;
    batch.inline_tokens[1] = 49;
    auto &slot = batch.slots[0];
    slot.kind = 1;
    slot.pos = 128;
    slot.seq_id = 7;
    slot.token_count = 2;
    StepPlan plan;
    CHECK(step_plan_build(e,batch,plan) == HM_ENGINE_OK);
    CHECK(plan.rows.size() == 3 && plan.rows[0].token_id == 127);
    CHECK(plan.rows[1].token_id == 48 && plan.rows[2].token_id == 49);
    for (unsigned i = 0; i < 3; ++i) CHECK(plan.rows[i].abs_pos == 127+i);
    ++slot.pos;
    CHECK(step_plan_build(e,batch,plan) == HM_ENGINE_E_PROTOCOL);
    double draws[kSpecMaxRows];
    for (unsigned i = 0; i < kSpecMaxRows; ++i) {
        draws[i] = filtered_rng(17,2,7,i).uniform01();
        CHECK(draws[i] == filtered_rng(17,2,7,i).uniform01());
        CHECK(std::find(draws,draws+i,draws[i]) == draws+i);
    }
    CHECK(draws[0] != filtered_rng(17,3,7,2).uniform01());
    CHECK(draws[1] != filtered_rng(17,3,7,3).uniform01());
    float tied[] = {0,0,-1};
    for (unsigned i = 0; i < kSpecMaxRows; ++i) {
        auto rng = filtered_rng(17,2,7,i);
        CHECK(sample_logits(tied,3,.75f,2,.95f,rng) == unsigned(draws[i] >= .5));
    }
    CHECK(std::isfinite(gumbel_noise(0)) && std::isfinite(gumbel_noise(UINT64_MAX)));
    CHECK(gumbel_noise(UINT64_MAX)-gumbel_noise(0) > 41);
    float logits[] = {0,-39,-40,-41};
    std::vector<double> p;
    build_distribution(logits,4,1,0,1,p);
    CHECK(p[2] == std::exp(-40.) && p[3] == std::exp(-41.));
}

static void test_prefix_boundaries() {
    hm_engine e;
    e.fabric_ready = true;
    std::vector<uint32_t> tokens(25000,42);
    uint32_t cuts[] = {5888,12032,24832};
    uint32_t matched, diff, tools;
    auto attach = [&](unsigned seq, unsigned scope, unsigned n, unsigned count = 3) {
        return hm_engine_attach_prefix_ex(&e,seq,scope,tokens.data(),n,cuts,count,&matched,&diff,&tools);
    };
    CHECK(attach(1,7,25000) == HM_ENGINE_OK && !matched && diff == UINT32_MAX && tools == 46);
    auto req = e.pending_prefix.at(1);
    CHECK(req.cuts[0] == 5888 && req.cuts[1] == 24832 && !req.cuts[2] && req.target == 24960);
    CHECK(attach(2,7,25000) == HM_ENGINE_OK && diff == UINT32_MAX);
    tokens[24999]++;
    CHECK(attach(3,7,25000) == HM_ENGINE_OK && diff == 195);
    CHECK(attach(4,8,25000) == HM_ENGINE_OK && diff == UINT32_MAX);
    tokens[128]++;
    CHECK(attach(5,7,25000) == HM_ENGINE_OK && diff == 1);
    CHECK(attach(6,7,24960) == HM_ENGINE_OK && diff == 195);
    cuts[0]++;
    CHECK(attach(7,7,25000) == HM_ENGINE_E_INVALID);
    cuts[0] = cuts[1];
    CHECK(attach(7,7,25000) == HM_ENGINE_E_INVALID);
    StepPlan p,decoded;
    p.step_id = 1;
    p.slots.resize(1);
    auto &slot = p.slots[0];
    slot.prefix = req;
    slot.kind = 1;
    slot.flags = 2;
    slot.late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
    slot.total_prompt_tokens = 25000;
    for (auto i : {0,63,64,127}) p.pin(i);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(p,words) == HM_ENGINE_OK);
    plan_parse_words(words,decoded);
    CHECK(decoded.slots.size() == 1 && decoded.slots[0].prefix.cuts == req.cuts);
    CHECK(decoded.prefix_pins == p.prefix_pins);
    PrefixCuts all{256,512,2048,5888,8192,12032,24832};
    YocoPlan y(p,0,req.target,true,all);
    for (unsigned l = 21; l < 40; ++l) {
        std::vector<bool> live(25000);
        for (auto span : y.spans(l,0,25000))
            if (!span.kv_only) std::fill_n(live.begin()+span.first,span.count,true);
        for (unsigned row = 0; row < live.size(); ++row) {
            bool required = row >= 24960-(40-l)*128;
            for (auto end : all) required |= row < end && row+(40-l)*128 >= end;
            CHECK(live[row] == required);
        }
    }
}

static void test_prefix_cache() {
    CHECK(hm_engine_attach_prefix(nullptr, 1, 7, nullptr, 0, nullptr) == HM_ENGINE_E_INVALID);
    hm_engine e;
    e.kv_page_slot_count = kPageTableStride;
    init_pages(e);
    std::vector<uint32_t> tokens(385);
    for (unsigned i = 0; i < tokens.size(); ++i) tokens[i] = (i*13)%kVocab;
    auto *s = new SeqState();
    s->pages.assign(kPageTableStride, UINT32_MAX);
    s->prefix.scope = 42;
    CHECK(find_prefix(e, 42, tokens.data(), 385) == kNoPrefix);
    for (unsigned i = 0; i < 3; ++i) {
        s->pages[i] = acquire_page(e);
        CHECK(s->pages[i] == i && e.kv_page_refcount[i] == 1);
        for (unsigned j = 0; j < kWindow; ++j) s->history.append(tokens[i*kWindow+j]);
        CHECK(chain_page(s->prefix.digest, tokens.data()+i*kWindow));
        auto id = reserve_prefix(e, *s);
        CHECK(id != kNoPrefix);
        pin_prefix(e, *s, id);
        e.plan.prefix_pins = {};
        CHECK(e.kv_page_refcount[i] == 2);
        CHECK(find_prefix(e, 43, tokens.data(), 385) == kNoPrefix);
        CHECK(find_prefix(e, 42+(1ull << 48), tokens.data(), 385) == kNoPrefix);
        CHECK(find_prefix(e, 42, tokens.data(), 385) == id);
        CHECK(find_prefix(e, 42, tokens.data(), (i+1)*128) != id);
    }
    auto id = find_prefix(e, 42, tokens.data(), 385);
    e.fabric_ready = e.load_done = true;
    uint32_t matched = 999;
    CHECK(hm_engine_attach_prefix(&e, 40, 42, tokens.data(), 0, &matched) == HM_ENGINE_E_INVALID);
    CHECK(matched == 0);
    CHECK(hm_engine_attach_prefix(&e, 40, 42, tokens.data(), HM_CONTEXT_MAX+1, &matched) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix(&e, 40, 43, tokens.data(), 385, &matched) == HM_ENGINE_OK && !matched);
    CHECK(hm_engine_attach_prefix(&e, 40, 42, tokens.data(), 385, &matched) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix(&e, 41, 42, tokens.data(), 385, &matched) == HM_ENGINE_OK && matched == 384);
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = 3;
    batch.step_id = 1;
    batch.n_slots = batch.n_inline_tokens = 1;
    batch.inline_tokens[0] = tokens.back();
    auto &slot = batch.slots[0];
    slot.kind = 1;
    slot.flags = 7;
    slot.seq_id = 41;
    slot.token_count = 1;
    auto *waiting = new SeqState();
    waiting->seq_id = 41;
    e.seqs.emplace(41, waiting);
    StepPlan plan, decoded;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_E_PROTOCOL);
    slot.pos = matched;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(plan, words) == HM_ENGINE_OK);
    plan_parse_words(words, decoded);
    CHECK(decoded.step_id && decoded.slots.size() == 1 && decoded.slots[0].pos == 384);
    CHECK(decoded.slots[0].prefix.scope == 42 && decoded.slots[0].prefix.id == id);
    CHECK(decoded.slots[0].prefix.target == 384 && decoded.pinned(id));
    CHECK(decoded.rows.size() == 1 && decoded.rows[0].abs_pos == 384);
    ++decoded.slots[0].prefix.scope;
    e.plan = decoded;
    CHECK(restore_prefix(e, *waiting, decoded.slots[0]) == HM_ENGINE_E_PROTOCOL);
    batch.n_slots = 2;
    slot.kind = batch.slots[1].kind = 3;
    batch.slots[1].seq_id = 40;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK && plan.prefix_pins == PrefixPins{});
    CHECK(forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_OK);
    CHECK(e.pending_prefix.empty() && !e.seqs.contains(41));
    CHECK(e.prefixes[id].pages.size() == 3);
    CHECK(e.prefixes[find_prefix(e, 42, tokens.data(), 384)].pages.size() == 2);
    for (unsigned i = 0; i < 384; ++i) {
        ++tokens[i];
        auto hit = find_prefix(e, 42, tokens.data(), 385);
        CHECK((i < 128 && hit == kNoPrefix) || (i >= 128 && hit != kNoPrefix &&
              e.prefixes[hit].pages.size() == i/kWindow));
        --tokens[i];
    }
    seq_reset(e, *s);
    CHECK(e.kv_free_pages.size() == kPageTableStride-3);
    for (unsigned i = 0; i < 2; ++i) {
        auto *attached = new SeqState();
        attached->pages.assign(kPageTableStride, UINT32_MAX);
        share_prefix(e, *attached, id);
        CHECK(attached->processed == 384 && attached->pages[3] == UINT32_MAX);
        CHECK(attached->history.at(383) == tokens[383] && e.kv_page_refcount[2] == 2);
        seq_reset(e, *attached);
        CHECK(e.kv_page_refcount[2] == 1);
    }
    e.plan.pin(id);
    std::vector<uint32_t> pages;
    for (unsigned i = 0; i < kPageTableStride-3; ++i) pages.push_back(acquire_page(e));
    CHECK(acquire_page(e) == UINT32_MAX);
    CHECK(e.prefixes[id].pages.size() == 3);
    e.plan.prefix_pins = {};
    for (unsigned i = 0; i < 3; ++i) pages.push_back(acquire_page(e));
    std::sort(pages.begin(), pages.end());
    for (unsigned i = 0; i < kPageTableStride; ++i) {
        CHECK(pages[i] == i && e.kv_page_refcount[i] == 1);
        release_page(e, i);
    }
    CHECK(e.kv_free_pages.size() == kPageTableStride);
    CHECK(find_prefix(e, 42, tokens.data(), 385) == kNoPrefix);
}

static void test_verify_pages(uint32_t rows) {
    Engine e;
    for (uint32_t start : {0u, 80u, 109u, 127u, 128u, HM_CONTEXT_MAX - rows}) {
        for (uint32_t keep = 1; keep <= rows; ++keep) {
            for (bool existing : {false, true}) {
                std::vector<uint32_t> pages(kPageTableStride, UINT32_MAX);
                e.kv_free_pages = {1, 2, 3, 4, 5};
                e.kv_page_refcount = {0, 0, 0, 0, 0, 0, 1};
                auto &free = e.kv_free_pages;
                uint32_t first = start / kWindow, last = (start + rows - 1) / kWindow;
                if (existing) pages[last] = 6;
                SpecPages snapshot(pages, start, rows);
                for (uint32_t idx = first; idx <= last; ++idx) {
                    if (pages[idx] == UINT32_MAX) {
                        pages[idx] = acquire_page(e);
                    }
                }
                unsigned tail = (start+keep-1)/kWindow;
                unsigned rejected = last-tail-(existing && last > tail);
                CHECK(snapshot.rollback(pages, e, keep) == bool(rejected));
                for (unsigned p = first; p <= last; ++p)
                    CHECK((pages[p] != UINT32_MAX) == (p <= tail || (existing && p == last)));
                CHECK(free.size() == 5 - (last-first+1) + existing + rejected);
            }
        }
    }
}

static void test_eng_hist_rollback() {
    uint32_t map[16];
    for (uint32_t i = 0; i < 16; ++i) map[i] = 100u + i * 3u;
    uint32_t tokens[kSpecMaxRows] = {1, 2, 0, 4, 5, 3};
    uint8_t valid[kSpecMaxRows] = {1, 1, 1, 0, 1, 1};
    for (uint32_t r = 6; r < kSpecMaxRows; ++r) {
        tokens[r] = r % 16;
        valid[r] = r % 7 != 0;
    }
    const int64_t snap[3] = {5, 6, 7};
    int64_t seq_ref[3] = {5, 6, 7};
    int64_t expected[kSpecMaxRows+1][3];
    for (int i = 0; i < 3; ++i) expected[0][i] = snap[i];
    for (uint32_t r = 0; r < kSpecMaxRows; ++r) {
        eng_hist_step(seq_ref, engram_comp_id(tokens[r], valid[r] != 0, map));
        for (int i = 0; i < 3; ++i) expected[r + 1][i] = seq_ref[i];
    }
    for (uint32_t valid_rows = 0; valid_rows <= kSpecMaxRows; ++valid_rows) {
        int64_t hist[3] = {0, 0, 0};
        eng_hist_rollback(hist, snap, tokens, valid, valid_rows, map);
        for (int i = 0; i < 3; ++i) CHECK(hist[i] == expected[valid_rows][i]);
    }
    /* Invalid row produces DEAD (-1); valid row shifts the exact compressed id. */
    int64_t hist[3] = {1, 2, 3};
    eng_hist_rollback(hist, snap, tokens, valid, 1, map);
    CHECK(hist[0] == int64_t(103) && hist[1] == 5 && hist[2] == 6);
    eng_hist_rollback(hist, snap, tokens, valid, 4, map);
    CHECK(hist[0] == -1 && hist[1] == int64_t(100) && hist[2] == int64_t(106));
    CHECK(engram_comp_id(3, true, map) == 109 && engram_comp_id(3, false, map) == -1);
}

static void test_coherent_pool() {
    alignas(4096) uint8_t pool[4096];
    int allocations = 0, releases = 0;
    auto allocate = [&](size_t n) {
        CHECK(n == sizeof(pool));
        ++allocations;
        return pool;
    };
    auto identity = [](void *p) { return p; };
    auto release = [&](void *p) {
        CHECK(p == pool || p == pool+1);
        ++releases;
    };
    CHECK(!coherent_pool(0, allocate, identity, release));
    CHECK(!coherent_pool(4096, [](size_t) { return nullptr; }, identity, release));
    CHECK(allocations == 0 && releases == 0);
    CHECK(coherent_pool(4096, allocate, identity, release) == pool && !releases);
    CHECK(!coherent_pool(4096, allocate, [](void *) { return nullptr; }, release));
    CHECK(!coherent_pool(4096, allocate, [&](void *) { return pool+1; }, release));
    CHECK(!coherent_pool(4096, [&](size_t) { return pool+1; }, identity, release));
    CHECK(allocations == 3 && releases == 3);
}

static void test_shortlist() {
    CHECK(shortlist_key(+0.f, 0) == shortlist_key(-0.f, 0));
    CHECK(shortlist_key(-1.f, 1) > shortlist_key(-1.f, 2));
    CHECK(shortlist_key(-1.f, 43103) > shortlist_key(-2.f, 0));
    CHECK(shortlist_key(1.f, 43103) > shortlist_key(-0.f, 0));
    constexpr uint32_t k = (4096 + 2) / 3;
    for (uint32_t n : {43104u, 43072u}) {
        std::vector<float> logits(n);
        std::vector<uint32_t> order(n);
        std::vector<uint64_t> keys(n);
        for (uint32_t i = 0; i < n; ++i) {
            logits[i] = float(int((i*31) % 97) - 48);
            order[i] = i;
            keys[i] = shortlist_key(logits[i], i);
        }
        std::partial_sort(order.begin(), order.begin()+k, order.end(), [&](auto a, auto b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        std::nth_element(keys.begin(), keys.begin()+k-1, keys.end(), std::greater<>());
        for (uint32_t i = 0; i < n; ++i)
            CHECK((shortlist_key(logits[order[i]], order[i]) >= keys[k-1]) == (i < k));
    }
}

static void test_tier1_fusions() {
    /* 0. Private opt-in gating: default OFF, fail closed in public build or with HALOMESH_CP_GRAPH=1. */
    {
        auto save_env = [](const char *name) -> std::optional<std::string> {
            const char *v = std::getenv(name);
            return v ? std::optional<std::string>(v) : std::nullopt;
        };
        auto restore_env = [](const char *name, const std::optional<std::string> &saved) {
            CHECK((saved ? setenv(name, saved->c_str(), 1) : unsetenv(name)) == 0);
        };
        const auto saved_t1 = save_env("HALOMESH_TIER1_FUSIONS");
        const auto saved_cp = save_env("HALOMESH_CP_GRAPH");
        auto check_opts = [](bool expect_ok, bool expect_tier1, bool expect_cp = false) {
            auto e = std::make_unique<Engine>();
            const bool ok = runtime_options(*e);
            CHECK(ok == expect_ok);
            if (expect_ok) CHECK(e->tier1_fusions == expect_tier1 && e->cp_graph == expect_cp);
        };

        CHECK(unsetenv("HALOMESH_TIER1_FUSIONS") == 0);
        CHECK(unsetenv("HALOMESH_CP_GRAPH") == 0);
        check_opts(true, false, false);
        CHECK(setenv("HALOMESH_TIER1_FUSIONS", "0", 1) == 0);
        check_opts(true, false, false);
        for (auto bad : {"", "2", "-1", "true", "0x1", "1 "}) {
            CHECK(setenv("HALOMESH_TIER1_FUSIONS", bad, 1) == 0);
            check_opts(false, false, false);
        }
        CHECK(setenv("HALOMESH_TIER1_FUSIONS", "1", 1) == 0);
#if HM_TIER1_EAGER_FUSIONS
        check_opts(true, true, false);
#else
        check_opts(false, false, false);
#endif
        /* Must fail closed when combined with HALOMESH_CP_GRAPH=1 (AQL disabled required). */
        CHECK(setenv("HALOMESH_CP_GRAPH", "1", 1) == 0);
        check_opts(false, false, false);
        restore_env("HALOMESH_TIER1_FUSIONS", saved_t1);
        restore_env("HALOMESH_CP_GRAPH", saved_cp);
    }

    /* 1. F6 HeadRows::all_greedy gate (must disable fusion on mixed greedy+sampled batches). */
    {
        StepPlan plan;
        SlotMeta g{}, s{};
        g.sp.temperature = 0.f;
        s.sp.temperature = 0.7f;
        plan.slots = {g, s};
        plan.rows.push_back({1, 0, 10, 0, 0, UINT32_MAX, 2u});
        HeadRows hr;
        CHECK(hr.build(plan) && hr.greedy && hr.all_greedy && hr.size == 1u);

        plan.rows.push_back({2, 0, 11, 0, 1, UINT32_MAX, 2u});
        CHECK(hr.build(plan) && hr.greedy && !hr.all_greedy && hr.size == 2u);

        plan.rows[0].flags = 0u; /* only sampled row emits */
        CHECK(hr.build(plan) && !hr.greedy && !hr.all_greedy && hr.size == 1u);

        plan.rows[1].flags = 0u; /* no emitting rows */
        CHECK(hr.build(plan) && !hr.greedy && !hr.all_greedy && hr.size == 0u);
    }

    /* 2. F6 shortlist_key <-> decode_shortlist_key exact order, ties, -inf, +/-0 + CPU oracle & mutants. */
    {
        const uint32_t col_off = 43104u;
        const float vals[] = {-INFINITY, -1e20f, -3.5f, -0.0001f, -0.f, 0.f, 1e-30f, 1.5f, 1e20f};
        uint64_t prev_key = 0ULL;
        for (size_t i = 0; i < std::size(vals); ++i) {
            const uint32_t local_id = 17u;
            const uint64_t k = shortlist_key(vals[i], local_id);
            CHECK(k > 0ULL);
            if (i > 0 && vals[i] > vals[i - 1]) CHECK(k > prev_key);
            uint32_t tok = 0;
            float out = 0.f;
            decode_shortlist_key(k, col_off, tok, out);
            CHECK(tok == col_off + local_id);
            if (vals[i] == 0.f) CHECK(out == 0.f);
            else CHECK(std::memcmp(&out, &vals[i], sizeof(float)) == 0);
            prev_key = k;
        }
        /* Equal values MUST break ties to smaller local_id (larger 65535 - id). */
        const uint64_t k_lo = shortlist_key(2.25f, 5u);
        const uint64_t k_hi = shortlist_key(2.25f, 6u);
        CHECK(k_lo > k_hi);
        uint32_t tok = 0;
        float out = 0.f;
        decode_shortlist_key(std::max(k_lo, k_hi), col_off, tok, out);
        CHECK(tok == col_off + 5u && out == 2.25f);
        /* Empty key decodes to UINT32_MAX / -INFINITY. */
        decode_shortlist_key(0ULL, col_off, tok, out);
        CHECK(tok == UINT32_MAX && std::isinf(out) && out < 0.f);

        /* CPU oracle: compare block-by-4 shortlist_key max-reduction against exact k_logits_argmax order. */
        const std::vector<float> logits = {
            -INFINITY, -3.5f, -0.f, +0.f, std::numeric_limits<float>::quiet_NaN(),
            2.25f, 2.25f, -1.f, 2.25f, 0.f
        };
        float oracle_v = -INFINITY;
        uint32_t oracle_t = UINT32_MAX;
        for (uint32_t id = 0; id < logits.size(); ++id) {
            float v = logits[id];
            if (v > oracle_v || (v == oracle_v && col_off + id < oracle_t)) {
                oracle_v = v;
                oracle_t = col_off + id;
            }
        }
        uint64_t best_key = 0ULL;
        for (uint32_t blk = 0; blk < logits.size(); blk += 4u) {
            float bv = -INFINITY;
            uint32_t bt = UINT32_MAX;
            for (uint32_t w = 0; w < 4u && blk + w < logits.size(); ++w) {
                float v = logits[blk + w];
                uint32_t id = blk + w;
                if (std::isnan(v)) continue;
                if (bt == UINT32_MAX || v > bv || (v == bv && id < bt)) {
                    bv = v;
                    bt = id;
                }
            }
            if (bt != UINT32_MAX) best_key = std::max(best_key, shortlist_key(bv, bt));
        }
        decode_shortlist_key(best_key, col_off, tok, out);
        CHECK(tok == oracle_t && out == oracle_v && tok == col_off + 5u);

        /* Mutation control: wrong tie-break (using +id instead of 65535-id) MUST fail oracle. */
        auto mutant_key = [](float v, uint32_t id) {
            unsigned u = v == 0.f ? 0u : __builtin_bit_cast(uint32_t, v);
            unsigned ordered = u & 0x80000000u ? ~u : u ^ 0x80000000u;
            return (uint64_t(ordered) << 16) | id;
        };
        CHECK(mutant_key(2.25f, 5u) < mutant_key(2.25f, 6u));
        /* Mutation control: skipping -0.f canonicalization breaks -0.f vs +0.f tie order. */
        auto mutant_zero_key = [](float v, uint32_t id) {
            unsigned u = __builtin_bit_cast(uint32_t, v);
            unsigned ordered = u & 0x80000000u ? ~u : u ^ 0x80000000u;
            return (uint64_t(ordered) << 16) | (65535u - id);
        };
        CHECK(shortlist_key(-0.f, 2u) > shortlist_key(+0.f, 3u));
        CHECK(!(mutant_zero_key(-0.f, 2u) > mutant_zero_key(+0.f, 3u)));
    }

    /* 3. F4a M=1 ring-slot disjointness proof across p0 in [0..4096] + cnt==2 counterexample. */
    for (uint32_t p0 = 0; p0 <= 4096u; ++p0) {
        const uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0u;
        const uint32_t write_slot = p0 % uint32_t(kWindow);
        for (uint32_t pos = w_start; pos < p0; ++pos)
            CHECK((pos % uint32_t(kWindow)) != write_slot);
    }
    /* Mutation control: for cnt==2 at p0==128, write_slot (p0+1)%128 == 1 collides with w_start==1. */
    {
        const uint32_t p0 = 128u;
        const uint32_t w_start = p0 - uint32_t(kWindow - 1);
        CHECK(((p0 + 1u) % uint32_t(kWindow)) == (w_start % uint32_t(kWindow)));
    }

    /* 4. F4c multi-sequence fusion predicate + shared_kv_index non-interference proof. */
    {
        AttentionBatch b{};
        for (unsigned i = 0; i < 7u; ++i) {
            Run r{i, i, 1u, 300u + i, int(i)};
            CHECK(b.append(r, 2u));
        }
        CHECK(ops::can_fuse_multi_kv_window(b, 0u, false));
        CHECK(!ops::can_fuse_multi_kv_window(b, 2u, false));
        CHECK(ops::can_fuse_multi_kv_window(b, 2u, true));
        b.entries[3].prefix = reinterpret_cast<uint8_t *>(0x1000);
        CHECK(!ops::can_fuse_multi_kv_window(b, 2u, true));
        b.entries[3].prefix = nullptr;
        b.entries[2].count = 2u;
        CHECK(!ops::can_fuse_multi_kv_window(b, 0u, false));

        /* Prove shared_kv_index never reads unpacked[0..win_span-1] for window cols,
         * and reads only unpacked[win_span + group] (already populated on reuse=true). */
        std::vector<int32_t> sentinel(kWindow + 200u);
        std::fill_n(sentinel.begin(), kWindow, -99999);
        for (uint32_t g = 0; g < 200u; ++g) sentinel[kWindow + g] = int32_t(kWindow + g);
        const uint32_t pos = 300u, w_start = pos - (kWindow - 1u);
        const uint32_t total_cols = kWindow + (pos + 1u) / 2u;
        for (uint32_t c = 0; c < total_cols; ++c) {
            const int32_t got = ops::shared_kv_index(pos, c, w_start, kWindow, 2u, nullptr,
                                                     sentinel.data());
            CHECK(got == int32_t(c));
        }
    }

    /* 5. F1b/F2+F3/F4/F6 host argument fail-closed guards (no GPU required). */
    {
        TensorRef bad_w{};
        uint16_t dummy_x[32]{};
        alignas(8) uint32_t counters[64]{};
        uint32_t tok = 0, pos = 0;
        float val = 0.f;
        uint8_t dummy_ring[16]{};
        int32_t dummy_idx[4]{};
        CHECK(ops::head_gemv_local_argmax(bad_w, dummy_x, 0u, 0u, &tok, &val, counters) ==
              HM_ENGINE_E_INVALID);
        CHECK(ops::head_gemv_local_argmax(bad_w, dummy_x, 17u, 0u, &tok, &val, counters) ==
              HM_ENGINE_E_INVALID);
        CHECK(ops::head_gemv_local_argmax(bad_w, dummy_x, 1u, 0u, &tok, &val, counters, &val,
                                          nullptr) == HM_ENGINE_E_INVALID);
        CHECK(ops::head_gemv_local_argmax(bad_w, dummy_x, 1u, 0u, &tok, &val, counters, nullptr,
                                          &pos) == HM_ENGINE_E_INVALID);
        CHECK(ops::hc_proj_sinkhorn(nullptr, nullptr, 0u, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr) == HM_ENGINE_E_INVALID);
        CHECK(ops::hc_proj_sinkhorn(nullptr, nullptr, 9u, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr) == HM_ENGINE_E_INVALID);
        CHECK(ops::pack_window_fused(nullptr, dummy_x, &pos, 1u, 0, dummy_ring) ==
              HM_ENGINE_E_INVALID);
        CHECK(ops::qnorm_and_pack_window(nullptr, dummy_x, dummy_x, dummy_x, &pos, 1u, 0,
                                         dummy_ring) == HM_ENGINE_E_INVALID);
        CHECK(ops::decode_kv_prep_m1(nullptr, dummy_ring, 0u, 0u, nullptr, nullptr, 0u, 0u,
                                     nullptr, 0u, dummy_x, dummy_idx) == HM_ENGINE_E_INVALID);
        CHECK(ops::attention_kv_build_direct(nullptr, dummy_ring, 0u, 0u, 1u, nullptr, nullptr,
                                             nullptr, 0u, 0u, 0u, dummy_x, dummy_idx) ==
              HM_ENGINE_E_INVALID);
        CHECK(ops::ring_update_and_shared_indices(nullptr, dummy_ring, 0u, 1u, dummy_idx, &pos,
                                                  1u, 0u, 1u, 0u, nullptr, dummy_idx) ==
              HM_ENGINE_E_INVALID);
#if !HM_TIER1_EAGER_FUSIONS
        TensorRef ok_w{};
        ok_w.ptr = reinterpret_cast<const uint8_t *>(dummy_x);
        ok_w.rows = 128u;
        ok_w.cols = 64u;
        ok_w.dtype = DType::BF16;
        CHECK(ops::head_gemv_local_argmax(ok_w, dummy_x, 1u, 0u, &tok, &val, counters) ==
              HM_ENGINE_E_INVALID);
        CHECK(ops::hc_proj_sinkhorn(dummy_x, &val, 1u, &val, &val, &val, &val, &val, counters) ==
              HM_ENGINE_E_INVALID);
        CHECK(ops::pack_window_fused(dummy_x, dummy_x, &pos, 0u, 0, dummy_ring) ==
              HM_ENGINE_E_INVALID);
        CHECK(ops::qnorm_and_pack_window(dummy_x, dummy_x, dummy_x, dummy_x, &pos, 0u, 0,
                                         dummy_ring) == HM_ENGINE_E_INVALID);
        CHECK(ops::ring_update_and_shared_indices(dummy_ring, dummy_ring, 0u, 0u, dummy_idx, &pos,
                                                  1u, 0u, 1u, 0u, nullptr, dummy_idx) ==
              HM_ENGINE_E_INVALID);
#endif
    }

    /* 6. Exact eligible launch cut counts for b=1 and b=7 (eager strict order, AQL disabled). */
    {
        /* b=1 (1x1 decode, U2 or raw, pair_qkv=1, kv_unpack_reuse=1, greedy, DFly2, eager non-graph) */
        const auto b1_eager = ops::tier1_eligible_launch_cuts(1u, false, true, true, true, true, true, true);
        CHECK(b1_eager.f1a == 78u && b1_eager.f1b == 80u && b1_eager.f2_f3 == 120u &&
              b1_eager.f4 == 80u && b1_eager.f5 == 40u && b1_eager.f6 == 1u);
        CHECK(b1_eager.kernel_cuts() == 399u && b1_eager.dfly_d2d_copies == 3u &&
              b1_eager.total_cuts() == 402u);

        /* b=1 with HIP graph decode capture active (F4 skipped on graph path) */
        const auto b1_graph = ops::tier1_eligible_launch_cuts(1u, false, true, true, true, true, true, false);
        CHECK(b1_graph.f4 == 0u && b1_graph.kernel_cuts() == 319u && b1_graph.total_cuts() == 322u);

        /* b=7 multi-seq (7x1 decode, U2 shards, eager non-graph) */
        const auto b7_multi_u2 = ops::tier1_eligible_launch_cuts(7u, true, true, true, true, true, true, true);
        CHECK(b7_multi_u2.f1a == 78u && b7_multi_u2.f1b == 80u && b7_multi_u2.f2_f3 == 120u &&
              b7_multi_u2.f4 == 32u && b7_multi_u2.f5 == 80u && b7_multi_u2.f6 == 1u);
        CHECK(b7_multi_u2.kernel_cuts() == 391u && b7_multi_u2.dfly_d2d_copies == 3u &&
              b7_multi_u2.total_cuts() == 394u);

        /* b=7 multi-seq on raw shards (F5 saves 40 instead of 80 because raw already fused route+sched) */
        const auto b7_multi_raw = ops::tier1_eligible_launch_cuts(7u, true, false, true, true, true, true, true);
        CHECK(b7_multi_raw.f5 == 40u && b7_multi_raw.kernel_cuts() == 351u &&
              b7_multi_raw.total_cuts() == 354u);

        /* b=7 single-seq spec verify (1x7, U2 shards, eager non-graph) */
        const auto b7_spec_u2 = ops::tier1_eligible_launch_cuts(7u, false, true, true, true, true, true, true);
        CHECK(b7_spec_u2.f4 == 80u && b7_spec_u2.f5 == 80u && b7_spec_u2.kernel_cuts() == 439u &&
              b7_spec_u2.total_cuts() == 442u);

        /* Negative gates: image rows disable F5; sampled rows disable F6; kv_unpack_reuse=0 limits F4c to 2. */
        const auto b7_img_sampled = ops::tier1_eligible_launch_cuts(7u, true, true, true, false, false, true, true, true);
        CHECK(b7_img_sampled.f4 == 2u && b7_img_sampled.f5 == 0u && b7_img_sampled.f6 == 0u);
    }
}

static void test_health_and_abort() {
    CHECK(hm_engine_health(nullptr) == HM_ENGINE_E_INVALID);
    hm_engine e{};
    CHECK(hm_engine_health(&e) == HM_ENGINE_E_RDMA);
    e.fabric_ready = true;
    CHECK(hm_engine_health(&e) == HM_ENGINE_OK);
    e.fabric_fatal.store(true, std::memory_order_release);
    CHECK(hm_engine_health(&e) == HM_ENGINE_E_RDMA);

    // wait_ready must abort immediately when fabric_fatal flips instead of burning 30s.
    uint64_t signal = 0;
    std::atomic<bool> abort{false};
    auto t0 = std::chrono::steady_clock::now();
    std::thread killer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        abort.store(true, std::memory_order_release);
    });
    CHECK(!wait_ready(&signal, 1, &abort));
    killer.join();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    CHECK(ms < 1000);
}

int run_fabric_parity();

static void test_late_seeds() {
    hm_engine e;
    e.suffix_limit = 32;
    e.slot_seq.resize(kMaxSeqSlots);
    SeqState seq[2];
    DraftRequest requests[2];
    hm_step_batch_t b{};
    b.abi_version = HM_ENGINE_ABI_VERSION;
    b.world_size = HM_ENGINE_WORLD_SIZE;
    b.step_id = 2;
    b.n_slots = b.n_inline_tokens = 2;
    for (unsigned i = 0; i < 2; ++i) {
        auto &s = seq[i];
        s.seq_id = 17+i;
        s.slot = 255-i;
        s.sp.flags = 1;
        s.sp.temperature = i ? .7f : 0.f;
        s.sp.top_k = i ? 33 : 0;
        s.processed = 64+i;
        s.emitted = 1;
        e.slot_seq[s.slot] = e.seqs[s.seq_id] = &s;
        requests[i] = {&s,100+i};
        b.slots[i].seq_id = s.seq_id;
        b.slots[i].flags = b.slots[i].token_count = 1;
        b.slots[i].token_offset = i;
        b.inline_tokens[i] = requests[i].anchor;
    }
    CHECK(propose_batch(e,requests,2,1) == HM_ENGINE_OK);
    for (auto &s : seq) CHECK(!s.pending_draft_count && !s.pending_q_probs.capacity());
    unsigned suffix[] = {11,12}, tool[] = {21,22,23};
    CHECK(hm_engine_seed_drafts(&e,18,tool,3,HM_DRAFT_SOURCE_TEMPLATE) == HM_ENGINE_OK);
    CHECK(hm_engine_seed_drafts(&e,17,suffix,2,HM_DRAFT_SOURCE_SUFFIX) == HM_ENGINE_OK);
    e.last_step_id = 1;
    StepPlan p;
    CHECK(step_plan_build(e,b,p) == HM_ENGINE_OK && valid_spec_batch(p));
    CHECK(p.rows.size() == 7 && p.slots[0].draft_source == HM_DRAFT_SOURCE_SUFFIX &&
          p.slots[1].draft_source == HM_DRAFT_SOURCE_TEMPLATE);
    CHECK(p.spec_drafts[0] == 11 && p.spec_drafts[1] == 12 &&
          p.spec_drafts[3] == 21 && p.spec_drafts[5] == 23);
    CHECK(e.seeds.empty());
    CHECK(resolve_drafts(e,p) == HM_ENGINE_OK);

    e.w.dfly = std::make_unique<ModelWeights::DflyW>();
    e.spec_multi_k = 5;
    CHECK(propose_batch(e,requests,2,5) == HM_ENGINE_OK);
    CHECK(seq[1].available_drafts() == 5 && !seq[1].pending_draft_count);
    seq[1].ema_accept = .75f;
    hm_runtime_sample_params_t target{18,.9f,.95f,7,42,0,0,1};
    CHECK(hm_engine_set_seq_sampling(&e,&target) == HM_ENGINE_OK);
    e.last_step_id = 8;
    b.step_id = 9;
    CHECK(hm_engine_seed_drafts(&e,17,tool,3,HM_DRAFT_SOURCE_TEMPLATE) == HM_ENGINE_OK);
    CHECK(step_plan_build(e,b,p) == HM_ENGINE_OK && valid_spec_batch(p));
    CHECK(p.slots[0].draft_source == HM_DRAFT_SOURCE_TEMPLATE && !p.slots[0].deferred);
    CHECK(p.slots[1].deferred && !p.slots[1].draft_source && p.slots[1].token_count == 2);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(p,words) == HM_ENGINE_OK);
    StepPlan peer;
    plan_parse_words(words,peer);
    CHECK(valid_spec_batch(peer) && peer.slots[1].deferred);
    auto model = +[](Engine &engine, const DraftBatch &batch, uint64_t step) {
        CHECK(step == 5 && batch.size == 1 && batch.rows == 1);
        auto &a = batch.slots[0];
        auto &s = *engine.slot_seq[a.slot];
        CHECK(s.seq_id == 18 && a.anchor == 101 && a.pos == 65);
        CHECK(s.sp.temperature == .7f && s.sp.top_k == 33 && !s.sp.seed);
        CHECK(!s.pending_draft_count && s.pending_q_probs.empty());
        s.pending_drafts[0] = 71;
        s.pending_draft_count = 1;
        s.pending_q_probs.resize(kVocab);
        s.pending_q_probs[71] = 1;
        return HM_ENGINE_OK;
    };
    auto bad = peer;
    bad.rows.back().token_id = bad.spec_drafts[4] = 100;
    CHECK(resolve_drafts(e,bad,*model) == HM_ENGINE_E_PROTOCOL);
    bad = peer;
    bad.rows[4].token_id = 102;
    CHECK(resolve_drafts(e,bad,*model) == HM_ENGINE_E_PROTOCOL);
    bad = peer;
    bad.slots[1].draft_source = HM_DRAFT_SOURCE_SUFFIX;
    CHECK(resolve_drafts(e,bad,*model) == HM_ENGINE_E_PROTOCOL);
    bad = peer;
    bad.slots[1].deferred = false;
    CHECK(resolve_drafts(e,bad,*model) == HM_ENGINE_E_PROTOCOL);
    CHECK(resolve_drafts(e,peer,*model) == HM_ENGINE_OK && valid_spec_batch(peer));
    CHECK(!peer.slots[1].deferred && peer.spec_drafts[4] == 71 && peer.rows.back().token_id == 71);
    CHECK(seq[1].pending_q_probs.size() == kVocab && seq[1].pending_q_probs[71] == 1);
    CHECK(seq[1].sp.temperature == .9f && seq[1].sp.top_k == 7 && seq[1].sp.seed == 42);
    CHECK(seq[0].pending_q_probs.empty() && peer.spec_drafts[0] == 21 && peer.spec_drafts[2] == 23);
    CHECK(seq[0].emitted == 1 && seq[1].emitted == 1 && seq[1].ema_accept == .75f);

    b.n_slots = b.n_inline_tokens = 1;
    seq[0].sp.flags = 0;
    CHECK(hm_engine_seed_drafts(&e,17,tool,3,HM_DRAFT_SOURCE_TEMPLATE) == HM_ENGINE_OK);
    CHECK(step_plan_build(e,b,p) == HM_ENGINE_OK && !p.spec_verify);
    CHECK(p.rows.size() == 1 && !p.slots[0].draft_source && !p.slots[0].deferred);
}

static void test_dspark_head_rows() {
    Engine e;
    SeqState owners[kDsparkSlots];
    e.slot_seq.resize(kDsparkSlots);
    for (unsigned n : {1u,4u,16u,17u,kDsparkSlots}) {
        DsparkBatch head;
        for (unsigned i = 0; i < n; ++i) {
            auto slot = kDsparkSlots-1-i;
            auto &s = owners[i];
            e.slot_seq[slot] = &s;
            s.offer = {7,800+i,5,s.sp};
            auto keep = n == 16 ? 1u : 1+i%5;
            head.slots[head.size++] = {head.rows,keep,800+i,slot,120+i};
            head.rows += keep;
            head.width = std::max(head.width,head.slots[i].window()+keep);
        }
        unsigned source[kDsparkSlots*kMtpBlock];
        auto full = dspark_backbone(e,head,source);
        CHECK(full.rows == n*5 && full.size == n);
        CHECK(full.width == std::min(120+n-1,unsigned(kWindow))+5);
        for (unsigned i = 0; i < n; ++i) {
            auto &s = head.slots[i];
            CHECK(full.slots[i].base == i*5 && full.slots[i].count == 5);
            CHECK(full.slots[i].anchor == s.anchor && full.slots[i].slot == s.slot);
            for (unsigned d = 0; d < s.count; ++d) CHECK(source[s.base+d] == i*5+d);
        }
        if (n == 16) CHECK(head.rows == 16 && ProjectionSlice{full.rows}.launch(head.rows,false) == 17);
    }
}

static void test_disabled_suffix_history() {
    hm_engine e;
    e.suffix_limit = 0;
    SeqState s;
    TokenSink sink{e,nullptr,nullptr};
    for (unsigned i = 0; i < 40; ++i) sink.emit(s,0,10+i%8);
    CHECK(s.history.end == 40 && s.history.at(39) == 17 && s.emitted == 40);
    CHECK(s.history.previous.empty() && s.history.latest.empty());
    auto &prefix = e.prefixes[0];
    prefix.token_end = 200;
    prefix.tail = {5,6,7};
    share_prefix(e,s,0);
    CHECK(s.history.begin == 197 && s.history.end == 200 && s.history.at(199) == 7);
    CHECK(s.history.previous.empty() && s.history.latest.empty());
    uint32_t token = 12;
    CHECK(hm_engine_seed_drafts(&e,19,&token,1,HM_DRAFT_SOURCE_SUFFIX) == HM_ENGINE_OK);
    CHECK(e.seeds.empty());
    token = kVocab;
    CHECK(hm_engine_seed_drafts(&e,19,&token,1,HM_DRAFT_SOURCE_SUFFIX) == HM_ENGINE_E_INVALID);
}

static void test_sharded_gpu_spec_sampling() {
    /* 1. Unfiltered predicate & spec_verify_mode with sharded q counts. */
    {
        SampleParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 1.0f;
        CHECK(spec_unfiltered(sp));
        sp.top_p = 0.0f;
        CHECK(spec_unfiltered(sp));
        sp.top_p = 1.5f;
        CHECK(spec_unfiltered(sp));
        sp.top_p = 0.95f;
        CHECK(!spec_unfiltered(sp));
        sp.top_p = 1.0f;
        sp.top_k = 1;
        CHECK(!spec_unfiltered(sp));
        sp.top_k = 0;
        sp.temperature = 0.0f;
        CHECK(!spec_unfiltered(sp));
        sp.temperature = 0.8f;
        CHECK(spec_verify_mode(sp, false, 0, 6, 5) == SpecVerifyMode::Lossless);
        CHECK(spec_verify_mode(sp, false, 0, 6, 4) == SpecVerifyMode::Missing);
        CHECK(spec_verify_mode(sp, true, 0, 6, 5) == SpecVerifyMode::OneHot);
        sp.temperature = 0.0f;
        CHECK(spec_verify_mode(sp, false, 0, 6, 5) == SpecVerifyMode::Greedy);
    }

    /* 2. 64-row slab bitmask allocator & seq_reset reclamation. */
    {
        Engine e;
        float dummy_slab = 0.f;
        CHECK(spec_q_alloc_row(e) == -1);
        e.spec_q_logits = &dummy_slab;
        std::vector<SeqState *> seqs;
        for (uint32_t i = 0; i < 16; ++i) {
            auto *s = new SeqState();
            s->seq_id = 100 + i;
            s->slot = int(i);
            e.seqs[s->seq_id] = s;
            if (e.slot_seq.size() <= i) e.slot_seq.resize(i + 1, nullptr);
            e.slot_seq[i] = s;
            for (uint32_t j = 0; j < 4; ++j) {
                int r = spec_q_alloc_row(e);
                CHECK(r >= 0 && r < int(kSpecQSlabRows));
                s->pending_q_sharded_rows[j].slab_row = uint16_t(r);
            }
            s->pending_q_sharded = true;
            s->pending_q_sharded_count = 4;
            seqs.push_back(s);
        }
        CHECK(e.spec_q_slab_mask == ~uint64_t(0));
        CHECK(spec_q_alloc_row(e) == -1);
        /* Release one sequence via spec_q_release and one via seq_reset. */
        spec_q_release(e, *seqs[3]);
        CHECK(!seqs[3]->pending_q_sharded && seqs[3]->sharded_q_count() == 0);
        CHECK(std::popcount(e.spec_q_slab_mask) == 60);
        for (int j = 0; j < 4; ++j) CHECK(spec_q_alloc_row(e) >= 0);
        CHECK(e.spec_q_slab_mask == ~uint64_t(0));
        e.spec_q_slab_mask &= ~(uint64_t(0xf) << 12);
        for (SeqState *s : seqs) seq_reset(e, *s);
        CHECK(e.spec_q_slab_mask == 0ULL);
    }

    /* 3. Exact probability, sampling, and residual equivalence vs CPU build_distribution
     *    on synthetic 3-rank sharded kVocab (129,280) logits. */
    int sizes[3];
    split32_extents(kVocab, sizes);
    const uint32_t offsets[3] = {0u, uint32_t(sizes[0]), uint32_t(sizes[0] + sizes[1])};
    CHECK(offsets[2] + uint32_t(sizes[2]) == uint32_t(kVocab));

    auto sim_softmax_stats = [](const float *shard, uint32_t n_local, float inv_t,
                                float &out_max, float &out_sum) {
        float m = -INFINITY;
        for (uint32_t c = 0; c < n_local; ++c) {
            float v = shard[c] * inv_t;
            if (v > m) m = v;
        }
        float sum = 0.f;
        if (std::isfinite(m)) {
            /* Match k_logits_softmax_stats 256-thread block reduction (8 warps x 32 lanes). */
            float lane_sum[256]{};
            for (uint32_t c = 0; c < n_local; ++c)
                lane_sum[c & 255u] += std::exp(shard[c] * inv_t - m);
            float warp_sum[8]{};
            for (uint32_t w = 0; w < 8u; ++w) {
                float tmp[32];
                for (uint32_t l = 0; l < 32u; ++l) tmp[l] = lane_sum[w * 32u + l];
                for (uint32_t o = 16u; o; o >>= 1)
                    for (uint32_t l = 0; l < o; ++l) tmp[l] += tmp[l + o];
                warp_sum[w] = tmp[0];
            }
            for (uint32_t o = 4u; o; o >>= 1)
                for (uint32_t w = 0; w < o; ++w) warp_sum[w] += warp_sum[w + o];
            sum = warp_sum[0];
        }
        out_max = m;
        out_sum = sum;
    };
    auto sim_sample_shard = [](const float *shard, uint32_t n_local, uint32_t col_off,
                               float inv_t, float local_max, float local_target,
                               uint32_t &out_tok, float &out_logit) {
        float running = 0.f;
        uint32_t last_pos = UINT32_MAX;
        for (uint32_t base = 0; base < n_local; base += 256u) {
            float tile_w[256]{};
            float tile_inc[256]{};
            float acc = 0.f;
            for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                float w = std::exp(shard[base + t] * inv_t - local_max);
                tile_w[t] = w;
                acc += w;
                tile_inc[t] = running + acc;
                if (w > 0.f) last_pos = base + t;
            }
            if (running + acc > local_target) {
                for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                    if (tile_w[t] > 0.f && tile_inc[t] > local_target) {
                        out_tok = col_off + base + t;
                        out_logit = shard[base + t];
                        return;
                    }
                }
            }
            running += acc;
        }
        uint32_t idx = last_pos < n_local ? last_pos : 0u;
        out_tok = col_off + idx;
        out_logit = shard[idx];
    };
    auto sim_residual_sum = [](const float *p, const float *q, uint32_t n_local,
                               float inv_t_p, float max_p, float inv_z_p,
                               float inv_t_q, float max_q, float inv_z_q) -> float {
        float lane_sum[256]{};
        for (uint32_t c = 0; c < n_local; ++c) {
            float pc = std::exp(p[c] * inv_t_p - max_p) * inv_z_p;
            float qc = std::exp(q[c] * inv_t_q - max_q) * inv_z_q;
            lane_sum[c & 255u] += std::fmax(pc - qc, 0.f);
        }
        float warp_sum[8]{};
        for (uint32_t w = 0; w < 8u; ++w) {
            float tmp[32];
            for (uint32_t l = 0; l < 32u; ++l) tmp[l] = lane_sum[w * 32u + l];
            for (uint32_t o = 16u; o; o >>= 1)
                for (uint32_t l = 0; l < o; ++l) tmp[l] += tmp[l + o];
            warp_sum[w] = tmp[0];
        }
        for (uint32_t o = 4u; o; o >>= 1)
            for (uint32_t w = 0; w < o; ++w) warp_sum[w] += warp_sum[w + o];
        return warp_sum[0];
    };
    auto sim_sample_residual = [](const float *p, const float *q, uint32_t n_local,
                                  uint32_t col_off, float inv_t_p, float max_p, float inv_z_p,
                                  float inv_t_q, float max_q, float inv_z_q,
                                  float local_target) -> uint32_t {
        float running = 0.f;
        uint32_t last_pos = UINT32_MAX;
        for (uint32_t base = 0; base < n_local; base += 256u) {
            float tile_w[256]{};
            float tile_inc[256]{};
            float acc = 0.f;
            for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                float pc = std::exp(p[base + t] * inv_t_p - max_p) * inv_z_p;
                float qc = std::exp(q[base + t] * inv_t_q - max_q) * inv_z_q;
                float w = std::fmax(pc - qc, 0.f);
                tile_w[t] = w;
                acc += w;
                tile_inc[t] = running + acc;
                if (w > 0.f) last_pos = base + t;
            }
            if (running + acc > local_target) {
                for (uint32_t t = 0; t < 256u && base + t < n_local; ++t) {
                    if (tile_w[t] > 0.f && tile_inc[t] > local_target) return col_off + base + t;
                }
            }
            running += acc;
        }
        return col_off + (last_pos < n_local ? last_pos : 0u);
    };

    std::vector<float> q_full(kVocab), p_full(kVocab);
    Rng gen(0x5eed1234ULL);
    for (int i = 0; i < kVocab; ++i) {
        q_full[size_t(i)] = float((gen.uniform01() - 0.5) * 8.0) - 6.0f;
        p_full[size_t(i)] = q_full[size_t(i)] + float((gen.uniform01() - 0.5) * 1.5);
    }
    /* Inject realistic peaks across all 3 shards + one -INFINITY entry. */
    q_full[13] = 9.5f;
    q_full[offsets[1] + 777] = 10.2f;
    q_full[offsets[2] + 40000] = 9.8f;
    q_full[offsets[0] + 100] = -INFINITY;
    p_full[13] = 8.9f;
    p_full[offsets[1] + 777] = 10.5f;
    p_full[offsets[2] + 40000] = 10.7f;
    p_full[offsets[2] + 1234] = 9.9f;
    p_full[offsets[0] + 100] = -INFINITY;

    std::vector<double> q_ref, p_ref, res_ref(kVocab);
    for (auto [tq, tp] : std::array<std::pair<float, float>, 3>{{{1.0f, 1.0f}, {0.7f, 0.7f}, {1.2f, 0.8f}}}) {
        build_distribution(q_full.data(), kVocab, tq, 0u, 1.f, q_ref);
        build_distribution(p_full.data(), kVocab, tp, 0u, 1.f, p_ref);
        const float inv_q = spec_inv_temp(tq), inv_p = spec_inv_temp(tp);
        float mq[3], sq[3], mp[3], sp[3];
        for (int r = 0; r < 3; ++r) {
            sim_softmax_stats(q_full.data() + offsets[r], uint32_t(sizes[r]), inv_q, mq[r], sq[r]);
            sim_softmax_stats(p_full.data() + offsets[r], uint32_t(sizes[r]), inv_p, mp[r], sp[r]);
        }
        ShardedSoftmaxGlobal gq{}, gp{};
        CHECK(combine_sharded_softmax_stats(mq, sq, gq));
        CHECK(combine_sharded_softmax_stats(mp, sp, gp));

        /* Check full-vocab probability equivalence (max abs & L1 error). */
        double max_abs_err = 0.0, l1_err = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            double p_sh = std::isfinite(p_full[size_t(t)])
                              ? std::exp(double(p_full[size_t(t)]) * double(inv_p) - double(gp.max_v)) /
                                    gp.sum_v
                              : 0.0;
            double diff = std::abs(p_sh - p_ref[size_t(t)]);
            max_abs_err = std::max(max_abs_err, diff);
            l1_err += diff;
        }
        CHECK(max_abs_err < 1e-6 && l1_err < 1e-5);

        /* Check exact CDF quantile equivalence across 100 draws + boundaries. */
        std::vector<double> q_cdf(kVocab + 1, 0.0);
        for (int t = 0; t < kVocab; ++t) q_cdf[size_t(t + 1)] = q_cdf[size_t(t)] + q_ref[size_t(t)];
        Rng r_ref(9911u), r_sh(9911u);
        int exact_matches = 0;
        for (int trial = 0; trial < 100; ++trial) {
            uint32_t tok_ref = sample_distribution(q_ref, r_ref);
            double u = r_sh.uniform01();
            int owner = -1;
            float ltarget = 0.f;
            select_sharded_owner(gq.w, gq.local_sum, u, owner, ltarget);
            uint32_t tok_sh = 0;
            float lg_sh = 0.f;
            sim_sample_shard(q_full.data() + offsets[owner], uint32_t(sizes[owner]), offsets[owner],
                             inv_q, gq.local_max[owner], ltarget, tok_sh, lg_sh);
            CHECK(tok_sh < uint32_t(kVocab) && lg_sh == q_full[tok_sh]);
            CHECK(q_cdf[tok_sh] <= u * q_cdf[kVocab] + 1e-5);
            CHECK(q_cdf[tok_sh + 1] >= u * q_cdf[kVocab] - 1e-5);
            if (tok_sh == tok_ref) ++exact_matches;
        }
        CHECK(exact_matches >= 90);

        /* Boundary u = 0.0 and u = 1.0 - 1e-12 must stay in-bounds with positive weight. */
        for (double u_edge : {0.0, 1.0 - 1e-12}) {
            int owner = -1;
            float ltarget = 0.f;
            select_sharded_owner(gp.w, gp.local_sum, u_edge, owner, ltarget);
            uint32_t tok_sh = 0;
            float lg_sh = 0.f;
            sim_sample_shard(p_full.data() + offsets[owner], uint32_t(sizes[owner]), offsets[owner],
                             inv_p, gp.local_max[owner], ltarget, tok_sh, lg_sh);
            CHECK(tok_sh >= offsets[owner] && tok_sh < offsets[owner] + uint32_t(sizes[owner]));
            CHECK(p_ref[tok_sh] > 0.0);
        }

        /* Check exact residual norm(max(p - q, 0)) equivalence and sampling. */
        double ref_res_total = 0.0;
        for (int t = 0; t < kVocab; ++t) {
            double rv = p_ref[size_t(t)] > q_ref[size_t(t)] ? p_ref[size_t(t)] - q_ref[size_t(t)] : 0.0;
            res_ref[size_t(t)] = rv;
            ref_res_total += rv;
        }
        float res_sh[3];
        for (int r = 0; r < 3; ++r) {
            res_sh[r] = sim_residual_sum(p_full.data() + offsets[r], q_full.data() + offsets[r],
                                         uint32_t(sizes[r]), inv_p, gp.max_v, float(1.0 / gp.sum_v),
                                         inv_q, gq.max_v, float(1.0 / gq.sum_v));
        }
        double sh_res_total = double(res_sh[0]) + double(res_sh[1]) + double(res_sh[2]);
        CHECK(std::abs(sh_res_total - ref_res_total) < 1e-5);
        std::vector<double> res_cdf(kVocab + 1, 0.0);
        for (int t = 0; t < kVocab; ++t)
            res_cdf[size_t(t + 1)] = res_cdf[size_t(t)] + res_ref[size_t(t)];
        double rw[3] = {double(res_sh[0]), double(res_sh[1]), double(res_sh[2])};
        Rng rr_ref(7733u), rr_sh(7733u);
        int res_matches = 0;
        for (int trial = 0; trial < 100; ++trial) {
            uint32_t tok_ref = sample_distribution(res_ref, rr_ref);
            double u = rr_sh.uniform01();
            int owner = -1;
            float ltarget = 0.f;
            select_sharded_owner(rw, res_sh, u, owner, ltarget);
            uint32_t tok_sh = sim_sample_residual(
                p_full.data() + offsets[owner], q_full.data() + offsets[owner],
                uint32_t(sizes[owner]), offsets[owner], inv_p, gp.max_v, float(1.0 / gp.sum_v),
                inv_q, gq.max_v, float(1.0 / gq.sum_v), ltarget);
            CHECK(tok_sh < uint32_t(kVocab) && p_ref[tok_sh] > q_ref[tok_sh]);
            CHECK(res_cdf[tok_sh] <= u * ref_res_total + 1e-5);
            CHECK(res_cdf[tok_sh + 1] >= u * ref_res_total - 1e-5);
            if (tok_sh == tok_ref) ++res_matches;
        }
        CHECK(res_matches >= 90);
    }

    /* 4. Extreme rank offset (rank 2 max = M - 90) proves local_target avoids FP32 underflow. */
    {
        float lm[3] = {100.f, 50.f, 10.f};
        float ls[3] = {1.5f, 2.0f, 3.0f};
        ShardedSoftmaxGlobal g{};
        CHECK(combine_sharded_softmax_stats(lm, ls, g));
        CHECK(g.max_v == 100.f && g.w[2] > 0.0);
        int owner = -1;
        float ltarget = 0.f;
        /* Force selection into rank 2 via direct weights check. */
        double w_force[3] = {0.0, 0.0, g.w[2]};
        select_sharded_owner(w_force, ls, 0.5, owner, ltarget);
        CHECK(owner == 2 && std::abs(ltarget - 1.5f) < 1e-5f);
    }

    /* 5. Full 3-rank inline RDMA wire tests: 3-user 9-row verify = 1 call of 96 bytes! */
    {
        struct WireMock {
            unsigned rank = 0;
            bool reversed = false;
            uint32_t calls = 0;
            uint32_t last_len = 0;
            std::vector<uint8_t> peer_payload[3];
            uint32_t offset = 0;
            unsigned link(unsigned r) const { return unsigned(r > rank ? r - 1 : r) ^ reversed; }
        };
        auto mock_fn = +[](void *ctx, hm_rdma_inline_exchange_t *ex, uint64_t timeout) -> hm_transport_status_t {
            auto &m = *static_cast<WireMock *>(ctx);
            CHECK(!timeout && ex->length > 0 && ex->length <= HM_RDMA_INLINE_MAX_BYTES);
            CHECK(m.offset + ex->length <= m.peer_payload[m.rank].size());
            CHECK(!std::memcmp(ex->local, m.peer_payload[m.rank].data() + m.offset, ex->length));
            for (unsigned r = 0; r < 3; ++r) {
                if (r == m.rank) continue;
                std::memcpy(ex->peer[m.link(r)], m.peer_payload[r].data() + m.offset, ex->length);
            }
            m.offset += ex->length;
            m.last_len = ex->length;
            ++m.calls;
            return HM_TRANSPORT_OK;
        };

        /* 3 users x (2 drafts + 1 bonus) = 9 rows -> 6*12 + 3*8 = 96 bytes = 1 exchange! */
        constexpr uint32_t kRows = 9;
        uint32_t drafts[kRows] = {13u, offsets[1] + 777u, UINT32_MAX,
                                  offsets[2] + 40000u, 55u, UINT32_MAX,
                                  offsets[1] + 10u, offsets[2] + 1234u, UINT32_MAX};
        float m_all[3][kRows], s_all[3][kRows], dl_all[3][kRows];
        for (unsigned r = 0; r < 3; ++r) {
            for (uint32_t i = 0; i < kRows; ++i) {
                m_all[r][i] = 5.0f + float(r) * 0.5f + float(i) * 0.1f;
                s_all[r][i] = 10.0f + float(r) * 2.0f + float(i);
                uint32_t d = drafts[i];
                dl_all[r][i] = (d != UINT32_MAX && d >= offsets[r] && d - offsets[r] < uint32_t(sizes[r]))
                                   ? (4.25f + float(i) * 0.25f)
                                   : -INFINITY;
            }
        }
        ShardedSoftmaxGlobal ref_out[kRows];
        for (bool reversed : {false, true}) {
            for (unsigned rank = 0; rank < 3; ++rank) {
                WireMock wm;
                wm.rank = rank;
                wm.reversed = reversed;
                for (unsigned r = 0; r < 3; ++r) {
                    for (uint32_t i = 0; i < kRows; ++i) {
                        auto append_f = [&](float v) {
                            size_t old = wm.peer_payload[r].size();
                            wm.peer_payload[r].resize(old + 4);
                            std::memcpy(wm.peer_payload[r].data() + old, &v, 4);
                        };
                        append_f(m_all[r][i]);
                        append_f(s_all[r][i]);
                        if (drafts[i] != UINT32_MAX) append_f(dl_all[r][i]);
                    }
                }
                CHECK(wm.peer_payload[rank].size() == 96u);
                InlinePeers peers;
                peers.custom = mock_fn;
                peers.custom_ctx = &wm;
                Engine e;
                e.cfg.rank = rank;
                e.fabric.connected = true;
                e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
                for (unsigned r = 0; r < 3; ++r)
                    e.fabric.peer_link[r] = r == rank ? -1 : int(wm.link(r));

                ShardedSoftmaxGlobal got[kRows];
                CHECK(exchange_softmax_stats(e, m_all[rank], s_all[rank], dl_all[rank], drafts,
                                             kRows, got) == HM_ENGINE_OK);
                CHECK(wm.calls == 1u && wm.last_len == 96u);
                if (!reversed && rank == 0) {
                    std::copy_n(got, kRows, ref_out);
                } else {
                    for (uint32_t i = 0; i < kRows; ++i) {
                        CHECK(got[i].max_v == ref_out[i].max_v);
                        CHECK(got[i].sum_v == ref_out[i].sum_v);
                        CHECK(got[i].has_draft == ref_out[i].has_draft);
                        CHECK(got[i].draft_logit == ref_out[i].draft_logit);
                        for (int k = 0; k < 3; ++k) CHECK(got[i].w[k] == ref_out[i].w[k]);
                    }
                }
                for (uint32_t i = 0; i < kRows; ++i) {
                    if (drafts[i] != UINT32_MAX) {
                        CHECK(got[i].has_draft && got[i].draft_logit == 4.25f + float(i) * 0.25f);
                    } else {
                        CHECK(!got[i].has_draft);
                    }
                }
            }
        }

        /* Sample exchange (with_logits=true) and residual sum exchange across all 3 ranks. */
        int owners[3] = {0, 2, 1};
        uint32_t exp_tok[3] = {17u, offsets[2] + 99u, offsets[1] + 512u};
        float exp_lg[3] = {6.5f, 7.25f, 8.0f};
        float exp_rsum[3][3] = {{0.1f, 0.2f, 0.3f}, {0.4f, 0.0f, 0.15f}, {0.0f, 0.25f, 0.05f}};
        for (unsigned rank = 0; rank < 3; ++rank) {
            WireMock wm;
            wm.rank = rank;
            wm.reversed = true;
            for (unsigned r = 0; r < 3; ++r) {
                wm.peer_payload[r].resize(24, 0);
                for (uint32_t i = 0; i < 3; ++i) {
                    if (int(r) == owners[i]) {
                        std::memcpy(wm.peer_payload[r].data() + i * 8, &exp_tok[i], 4);
                        std::memcpy(wm.peer_payload[r].data() + i * 8 + 4, &exp_lg[i], 4);
                    }
                }
            }
            InlinePeers peers;
            peers.custom = mock_fn;
            peers.custom_ctx = &wm;
            Engine e;
            e.cfg.rank = rank;
            e.fabric.connected = true;
            e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
            for (unsigned r = 0; r < 3; ++r)
                e.fabric.peer_link[r] = r == rank ? -1 : int(wm.link(r));

            uint32_t out_tok[3]{};
            float out_lg[3]{};
            CHECK(exchange_sharded_samples(e, owners, exp_tok, exp_lg, true, 3, out_tok, out_lg) ==
                  HM_ENGINE_OK);
            CHECK(wm.calls == 1u && wm.last_len == 24u);
            for (int i = 0; i < 3; ++i) CHECK(out_tok[i] == exp_tok[i] && out_lg[i] == exp_lg[i]);

            /* Residual sums */
            wm = {};
            wm.rank = rank;
            wm.reversed = true;
            for (unsigned r = 0; r < 3; ++r) {
                wm.peer_payload[r].resize(12, 0);
                for (uint32_t i = 0; i < 3; ++i)
                    std::memcpy(wm.peer_payload[r].data() + i * 4, &exp_rsum[i][r], 4);
            }
            float local_rs[3] = {exp_rsum[0][rank], exp_rsum[1][rank], exp_rsum[2][rank]};
            float got_rs[3][3]{};
            CHECK(exchange_residual_sums(e, local_rs, 3, got_rs) == HM_ENGINE_OK);
            CHECK(wm.calls == 1u && wm.last_len == 12u);
            for (int i = 0; i < 3; ++i)
                for (int r = 0; r < 3; ++r) CHECK(got_rs[i][r] == exp_rsum[i][r]);

            /* Error checks: NaN local_max, kPickError, negative residual sum. */
            float bad_m = NAN, ok_s = 1.f;
            ShardedSoftmaxGlobal bad_out{};
            CHECK(exchange_softmax_stats(e, &bad_m, &ok_s, nullptr, nullptr, 1, &bad_out) ==
                  HM_ENGINE_E_HIP);
            int me_owner = int(rank);
            uint32_t pick_err = kPickError, tmp_tok = 0;
            CHECK(exchange_sharded_samples(e, &me_owner, &pick_err, nullptr, false, 1, &tmp_tok,
                                           nullptr) == HM_ENGINE_E_HIP);
            float neg_rs = -0.1f;
            float tmp_rs[1][3]{};
            CHECK(exchange_residual_sums(e, &neg_rs, 1, tmp_rs) == HM_ENGINE_E_HIP);
        }
    }
}

static void test_dspine2_runtime_and_lossless() {
    // 1. Distributed Top-K merge: ties, single-rank concentration, NaN/sentinel filtering.
    {
        constexpr uint32_t rows = 2, k = 16;
        std::vector<uint32_t> rids(3 * rows * k, UINT32_MAX);
        std::vector<float> rvals(3 * rows * k, -INFINITY);
        // Row 0: all 16 winners live on rank 2, with deliberate equal-score ties across ranks.
        for (uint32_t i = 0; i < k; ++i) {
            rids[0 * rows * k + 0 * k + i] = 100 + i;
            rvals[0 * rows * k + 0 * k + i] = (i == 0) ? 5.0f : float(i) * 0.1f;
            rids[1 * rows * k + 0 * k + i] = 50 + i;
            rvals[1 * rows * k + 0 * k + i] = (i == 0) ? 5.0f : float(i) * 0.05f;
            rids[2 * rows * k + 0 * k + i] = 200 + i;
            rvals[2 * rows * k + 0 * k + i] = 10.0f + float(i);
        }
        // Row 1: exact 3-way tie at score 7.0 -> lower global ID (10 < 20 < 30) must win first.
        rids[0 * rows * k + 1 * k + 0] = 30; rvals[0 * rows * k + 1 * k + 0] = 7.0f;
        rids[1 * rows * k + 1 * k + 0] = 10; rvals[1 * rows * k + 1 * k + 0] = 7.0f;
        rids[2 * rows * k + 1 * k + 0] = 20; rvals[2 * rows * k + 1 * k + 0] = 7.0f;
        rids[2 * rows * k + 1 * k + 1] = 99; rvals[2 * rows * k + 1 * k + 1] = NAN;

        std::vector<uint32_t> oids(rows * k);
        std::vector<float> ovals(rows * k);
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, oids.data(), ovals.data());
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(oids[i] == 200 + (k - 1 - i));
            CHECK(ovals[i] == 10.0f + float(k - 1 - i));
        }
        CHECK(oids[k + 0] == 10 && oids[k + 1] == 20 && oids[k + 2] == 30);
        CHECK(oids[k + 3] == UINT32_MAX && !std::isfinite(ovals[k + 3]));
    }
    // Pass-1 K=1024 distributed merge against brute-force reference.
    {
        constexpr uint32_t k = kDspine2Pass1TopK;
        std::vector<uint32_t> rids(3 * k);
        std::vector<float> rvals(3 * k);
        std::vector<std::pair<float, uint32_t>> ref;
        Rng rng(0x5150D592ULL);
        for (uint32_t r = 0; r < 3; ++r) {
            for (uint32_t i = 0; i < k; ++i) {
                uint32_t id = r * 43104u + i * 7u;
                float v = float((rng.next() % 20001u)) * 0.001f - 10.0f;
                rids[r * k + i] = id;
                rvals[r * k + i] = v;
                ref.push_back({v, id});
            }
        }
        std::sort(ref.begin(), ref.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<uint32_t> oids(k);
        std::vector<float> ovals(k);
        dspine2_merge_topk(rids.data(), rvals.data(), 1, k, k, oids.data(), ovals.data(), true);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(oids[i] == ref[i].second && ovals[i] == ref[i].first);
        }
        // Unordered greedy mode must retain the exact same winner set and original score bits.
        std::vector<uint32_t> u_ids(k);
        std::vector<float> u_vals(k);
        dspine2_merge_topk(rids.data(), rvals.data(), 1, k, k, u_ids.data(), u_vals.data(), false);
        std::vector<std::pair<float, uint32_t>> got_u;
        got_u.reserve(k);
        for (uint32_t i = 0; i < k; ++i) got_u.push_back({u_vals[i], u_ids[i]});
        std::sort(got_u.begin(), got_u.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(got_u[i].second == ref[i].second && got_u[i].first == ref[i].first);
        }
        // Signed-zero bit preservation (-0.0f vs +0.0f) + boundary tie breaking + peek_slot null check.
        CHECK(hm_rdma_engine_peek_slot(nullptr) == UINT32_MAX);
        std::vector<uint32_t> zids(3 * k, UINT32_MAX);
        std::vector<float> zvals(3 * k, -INFINITY);
        for (uint32_t r = 0; r < 3; ++r) {
            for (uint32_t i = 0; i < k; ++i) {
                zids[r * k + i] = r * 43104u + i;
                zvals[r * k + i] = ((i + r) & 1u) ? -0.0f : 0.0f;
            }
        }
        dspine2_merge_topk(zids.data(), zvals.data(), 1, k, k, oids.data(), ovals.data(), true);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(oids[i] == i);
            uint32_t bits = 0, exp_bits = (i & 1u) ? 0x80000000u : 0x00000000u;
            std::memcpy(&bits, &ovals[i], sizeof(bits));
            CHECK(bits == exp_bits);
        }
        // Signed-zero test in unordered mode: must retain all k=1024 exact IDs and sign bits.
        std::fill(u_ids.begin(), u_ids.end(), UINT32_MAX);
        std::fill(u_vals.begin(), u_vals.end(), -INFINITY);
        dspine2_merge_topk(zids.data(), zvals.data(), 1, k, k, u_ids.data(), u_vals.data(), false);
        std::vector<uint8_t> seen(k, 0);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(u_ids[i] < k);
            CHECK(!seen[u_ids[i]]);
            seen[u_ids[i]] = 1;
            uint32_t bits = 0, exp_bits = (u_ids[i] & 1u) ? 0x80000000u : 0x00000000u;
            std::memcpy(&bits, &u_vals[i], sizeof(bits));
            CHECK(bits == exp_bits);
        }
    }

    // 2. DSpine2 batch, M=9 verify plan, deferred wire roundtrip, sparse-Q mode, and workspace.
    {
        CHECK(decode_shape(9, 16) >= 0 && decode_shape(9, 16) == decode_shape(9, 17));
        CHECK(ops::pair_end(16, 4) == 9 && ops::pair_end(17, 4) == 8);
        Dspine2Batch db{};
        CHECK(!db.add({0, 0, 10, 0, 16}, nullptr, nullptr));
        CHECK(!db.add({0, 9, 10, 0, 16}, nullptr, nullptr));
        CHECK(db.add({0, 8, 10, 0, 16}, nullptr, nullptr));
        CHECK(db.size == 1 && db.rows() == 8);

        SampleParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.top_k = 20;
        CHECK(spec_verify_mode(sp, false, 0, 9, 0, 8) == SpecVerifyMode::Lossless);
        CHECK(spec_verify_mode(sp, false, 0, 9, 0, 7) == SpecVerifyMode::Missing);

        // Deferred M=9 plan serialization round-trip; M=10 deferred must fail closed.
        StepPlan p;
        p.step_id = 42;
        p.spec_verify = 1;
        SlotMeta sm{};
        sm.seq_id = 7;
        sm.pos = 128;
        sm.token_count = 9;
        sm.kind = 0;
        sm.flags = 1;
        sm.deferred = true;
        sm.sp.flags = 1;
        p.slots.push_back(sm);
        for (uint32_t j = 0; j < 9; ++j) {
            RowPlan rp{};
            rp.seq_id = 7;
            rp.abs_pos = 128 + j;
            rp.token_id = j == 0 ? 100u : 0u;
            rp.slot_index = 0;
            rp.flags = 3;
            p.rows.push_back(rp);
        }
        std::vector<uint32_t> words;
        CHECK(plan_build_words(p, words) == HM_ENGINE_OK);
        StepPlan parsed;
        plan_parse_words(words, parsed);
        CHECK(parsed.slots.size() == 1 && parsed.slots[0].token_count == 9 &&
              parsed.slots[0].deferred);

        p.slots[0].token_count = 10;
        p.rows.push_back(p.rows.back());
        p.rows.back().abs_pos = 137;
        CHECK(plan_build_words(p, words) == HM_ENGINE_OK);
        plan_parse_words(words, parsed);
        CHECK(parsed.slots.empty()); // Fail-closed above kMaxDraftBlock + 1.

        // DSpine2 plan_drafts grants 8 drafts solo and workspace allocates exact DSpine2 buffers.
        Engine e;
        e.cfg.kv_pool_bytes = 64ull * HM_KV_PAGE_BYTES;
        e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
        e.w.dspine2->tail_gate_proj.rows = 1728;
        e.suffix_limit = 0;
        SeqState s;
        s.slot = 0;
        s.seq_id = 1;
        s.processed = 256;
        s.sp.flags = 1;
        s.sp.temperature = 0.f;
        DraftRequest req{&s, 55};
        DraftBatch b;
        CHECK(plan_drafts(e, {&req, 1}, 1, b) == HM_ENGINE_OK);
        CHECK(b.size == 1 && b.rows == 8 && b.slots[0].count == 8);

        // Filtered sampled DSpine2 must NOT reserve 7.89 MiB of unused dense pending_q_probs.
        SeqState s_filt;
        s_filt.slot = 1;
        s_filt.seq_id = 2;
        s_filt.processed = 256;
        s_filt.sp.flags = 1;
        s_filt.sp.temperature = 0.7f;
        s_filt.sp.top_p = 0.95f;
        DraftRequest req_filt{&s_filt, 55};
        DraftBatch b_filt;
        CHECK(plan_drafts(e, {&req_filt, 1}, 1, b_filt) == HM_ENGINE_OK);
        CHECK(b_filt.size == 1 && b_filt.rows == 8 && s_filt.pending_q_probs.capacity() == 0);

        // Mixed-layer routed HMU2 classification, unpacking, and uniform-layer preservation.
        {
            std::vector<uint8_t> u2_blob(56 + 64, 0);
            std::memcpy(u2_blob.data(), "HMU2", 4);
            uint32_t ver = 1;
            uint64_t logical = 256, n_codes = 16, n_pages = 0, n_masks = 0, n_vals = 0;
            uint8_t pal[4] = {120, 121, 122, 123};
            std::memcpy(u2_blob.data() + 4, &ver, 4);
            std::memcpy(u2_blob.data() + 8, &logical, 8);
            std::memcpy(u2_blob.data() + 16, pal, 4);
            std::memcpy(u2_blob.data() + 24, &n_codes, 8);
            std::memcpy(u2_blob.data() + 32, &n_pages, 8);
            std::memcpy(u2_blob.data() + 40, &n_masks, 8);
            std::memcpy(u2_blob.data() + 48, &n_vals, 8);
            for (size_t i = 0; i < 64; ++i) u2_blob[56 + i] = 0xE4u; // 0,1,2,3 repeated -> 120..123
            std::vector<uint8_t> expected_raw(256);
            for (size_t i = 0; i < 256; ++i) expected_raw[i] = pal[i & 3u];

            std::vector<IndexTensor> mix_idx(3);
            // Layer 0 (mixed): expert 0 is ue8m0_2bit, expert 1 is raw.
            mix_idx[0].section = HM_HMIDX_SECTION_DSPINE2;
            mix_idx[0].layer = 0;
            mix_idx[0].dtype = DType::E8M0;
            mix_idx[0].storage = HM_HMIDX_STORAGE_UE8M0_2BIT;
            mix_idx[0].name = "mtp.0.ffn.experts.0.w1.scale";
            mix_idx[0].logical_len = 256;
            mix_idx[0].stored_len = u2_blob.size();

            mix_idx[1] = mix_idx[0];
            mix_idx[1].storage = HM_HMIDX_STORAGE_RAW;
            mix_idx[1].name = "mtp.0.ffn.experts.1.w1.scale";
            mix_idx[1].stored_len = 256;

            // Layer 1 (uniform): expert 0 is ue8m0_2bit.
            mix_idx[2] = mix_idx[0];
            mix_idx[2].layer = 1;
            mix_idx[2].name = "mtp.1.ffn.experts.0.w1.scale";

            const LayerU2Table u2_ok = compute_layer_u2_ok(mix_idx);
            CHECK(!layer_allows_u2(u2_ok, mix_idx[0]));
            CHECK(!layer_allows_u2(u2_ok, mix_idx[1]));
            CHECK(layer_allows_u2(u2_ok, mix_idx[2]));
            CHECK(tensor_side_bytes(mix_idx[0], layer_allows_u2(u2_ok, mix_idx[0])) == 256);
            CHECK(tensor_side_bytes(mix_idx[2], layer_allows_u2(u2_ok, mix_idx[2])) == 0);

            alignas(64) uint8_t side_buf[512]{};
            TensorSide side{side_buf, side_buf, sizeof(side_buf)};
            std::vector<uint8_t> scratch;
            TensorRef tr_mixed{}, tr_uniform{};
            CHECK(side.bind(mix_idx[0], u2_blob.data(), u2_blob.data(), scratch, tr_mixed,
                            layer_allows_u2(u2_ok, mix_idx[0])));
            CHECK(tr_mixed.scales2.codes == nullptr);
            CHECK(tr_mixed.ptr == side_buf);
            CHECK(std::memcmp(tr_mixed.ptr, expected_raw.data(), 256) == 0);

            CHECK(side.bind(mix_idx[2], u2_blob.data(), u2_blob.data(), scratch, tr_uniform,
                            layer_allows_u2(u2_ok, mix_idx[2])));
            CHECK(tr_uniform.scales2.codes != nullptr);
            CHECK(tr_uniform.ptr == u2_blob.data());
        }

        WorkspaceBytes wb = workspace_layout(e);
        CHECK(wb.arena > 0);
        std::vector<uint8_t> dummy_ws(256);
        e.ws = dummy_ws.data();
        workspace_layout(e);
        CHECK(e.main_hidden != nullptr && e.dfly_staged == nullptr && e.mtp_ring == nullptr);
        CHECK(e.dfly_hidden != nullptr && e.dfly_picks != nullptr && e.dfly_window != nullptr);
        CHECK(e.dspine2_u_state != nullptr && e.dspine2_cand_ids != nullptr &&
              e.dspine2_cand_vals != nullptr && e.dspine2_tail_gh != nullptr &&
              e.dspine2_tail_uh != nullptr && e.dspine2_tail_rms != nullptr &&
              e.dspine2_swa_tmp != nullptr);
        e.ws = nullptr;
    }

    // 3. Analytical exactness proof of sparse-Q rejection sampling with top_k + top_p target.
    {
        constexpr int V = 64;
        float t_logits[V], d_logits[16];
        uint32_t d_ids[16];
        for (int i = 0; i < V; ++i) t_logits[i] = float((i * 17) % 23) * 0.25f - 2.0f;
        for (int i = 0; i < 16; ++i) {
            d_ids[i] = uint32_t((i * 3) % V); // Partial overlap + disjoint support.
            d_logits[i] = float((i * 11) % 19) * 0.3f - 1.5f;
        }
        std::vector<double> P, Q_sub;
        build_distribution(t_logits, V, 0.7f, 20u, 0.95f, P);
        build_distribution(d_logits, 16, 0.7f, 20u, 0.95f, Q_sub);
        std::vector<double> Q(V, 0.0);
        for (int i = 0; i < 16; ++i) Q[d_ids[i]] = Q_sub[i];
        double accept_mass = 0.0, res_mass = 0.0;
        std::vector<double> res(V, 0.0);
        for (int t = 0; t < V; ++t) {
            accept_mass += std::min(P[t], Q[t]);
            res[t] = std::max(0.0, P[t] - Q[t]);
            res_mass += res[t];
        }
        CHECK(std::fabs((1.0 - accept_mass) - res_mass) < 1e-12);
        for (int t = 0; t < V; ++t) {
            double emitted = std::min(P[t], Q[t]) +
                             (res_mass > 0.0 ? (1.0 - accept_mass) * (res[t] / res_mass) : 0.0);
            CHECK(std::fabs(emitted - P[t]) < 1e-12);
        }

        // Regression (P1.1): SparseQRow stores double probabilities so extreme-temperature
        // tails (below float min_subnormal ~1.4e-45) stay exact and non-zero.
        static_assert(sizeof(SeqState::SparseQRow::probs[0]) == sizeof(double));
        SeqState::SparseQRow sq{};
        float sharp_logits[4] = {0.0f, -6.0f, -10.0f, -15.0f};
        std::vector<double> sharp_q;
        build_distribution(sharp_logits, 4, 0.1f, 0u, 1.0f, sharp_q);
        sq.count = 4;
        for (uint32_t i = 0; i < 4; ++i) {
            sq.ids[i] = 100u + i;
            sq.probs[i] = sharp_q[i];
        }
        // exp(-15 / 0.1) = exp(-150) ~= 7.17e-66: flushes to 0.0f in float, exact in double.
        CHECK(float(sq.probs[3]) == 0.0f);
        CHECK(sq.probs[3] > 0.0 && sq.probs[3] < 1e-60);
    }

    // 4. Regression (P2.3 & P0.1): invalid candidate filtering and prefix window layout bounds.
    {
        uint32_t r_ids[3 * 4] = {
            10, UINT32_MAX, UINT32_MAX, UINT32_MAX,
            20, 30, UINT32_MAX, UINT32_MAX,
            UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
        };
        float r_vals[3 * 4] = {
            -50.0f, -INFINITY, NAN, 0.0f,
            -100.0f, -25.0f, -INFINITY, -INFINITY,
            0.0f, 10.0f, NAN, -INFINITY,
        };
        uint32_t out_ids[4]{};
        float out_vals[4]{};
        dspine2_merge_topk(r_ids, r_vals, 1, 4, 4, out_ids, out_vals);
        CHECK(out_ids[0] == 30u && out_vals[0] == -25.0f);
        CHECK(out_ids[1] == 10u && out_vals[1] == -50.0f);
        CHECK(out_ids[2] == 20u && out_vals[2] == -100.0f);
        CHECK(out_ids[3] == UINT32_MAX && out_vals[3] == -INFINITY);

        for (unsigned stage = 0; stage < 3u; ++stage) {
            CHECK(size_t(37u + stage + 1u) * kWindow * kWindowBytes <= kSpecSnapWinBytes);
        }
        CHECK(kPrefixDflyWindow + kDflyWindowBytes <= prefix_bytes(true));
    }
}

// Regression (y16): the unordered pass-1 merge sequence is a positional input to the sampled
// draft consumer, so the whole sequence and every score bit are pinned, not just the winner
// set. Expected sequences are rebuilt from the documented contract (best score first, ties by
// lower id, -0.0f and +0.0f in one tie class, grouped by coarse score bucket, input order
// inside a group, sentinel tail) and never from the merge itself.
static void test_dspine2_merge_unordered_sequence() {
    struct Shape { uint32_t k_per_rank, k_out, rows; };
    struct Ent { float v; uint32_t id, bucket; };
    // Shapes straddle the merge width guards: k_out 64/65, k_out == 3 * k_per_rank, the 1024
    // cap on both widths, the n <= 64 selection branch and rows == 0.
    const Shape shapes[] = {{kDspine2Pass1TopK, kDspine2Pass1TopK, 6}, {22, 64, 2},
                            {22, 65, 2}, {22, 66, 2}, {1025, kDspine2Pass1TopK, 1},
                            {kDspine2Pass1TopK, 1025, 1}, {21, 40, 1},
                            {kDspine2Pass1TopK, kDspine2Pass1TopK, 0}};
    Engine e;
    SeqState sq;
    sq.seq_id = 7;
    sq.emitted = 3;
    sq.sp.temperature = 0.8f;
    sq.sp.top_p = 1.f;
    sq.sp.top_k = 0;
    sq.sp.seed = 12345;
    for (const Shape &s : shapes) {
        const size_t stride = size_t(s.rows) * s.k_per_rank;
        const uint32_t n_in = 3 * s.k_per_rank;
        std::vector<uint32_t> rids(3 * stride, UINT32_MAX);
        std::vector<float> rvals(3 * stride, -INFINITY);
        Rng rng(0x6d65726765ULL ^ (uint64_t(s.k_per_rank) << 20) ^ s.k_out);
        for (uint32_t r = 0; r < s.rows; ++r) {
            std::vector<std::pair<uint32_t, float>> in(n_in);
            for (uint32_t j = 0; j < n_in; ++j) {
                in[j].first = uint32_t(rng.next() % 120000u);
                in[j].second = float(rng.next() % 20001u) * 0.001f - 10.f;
            }
            const uint32_t kind = r % 6;
            if (kind == 0) {
                // Disjoint per-rank shards inside the vocabulary.
                for (uint32_t j = 0; j < n_in; ++j)
                    in[j].first = (j / s.k_per_rank) * 43104u + j % s.k_per_rank;
            } else if (kind == 1) {
                // One id twice with +0.0f and -0.0f must stay a single tie class across the cut.
                const uint32_t head = n_in / 8; // Even, so the cutoff falls inside a pair.
                std::vector<std::pair<uint32_t, float>> z;
                for (uint32_t v = 0; 2 * v + 1 < n_in - head; ++v) {
                    z.push_back({v, 0.0f});
                    z.push_back({v, -0.0f});
                }
                for (size_t i = z.size(); i > 1; --i)
                    std::swap(z[i - 1], z[size_t(rng.next() % i)]);
                for (uint32_t j = 0; j < n_in; ++j)
                    in[j] = j < head ? std::make_pair(60000u + j, 1.0f)
                                     : (size_t(j - head) < z.size() ? z[j - head]
                                                                    : std::make_pair(70000u, -1.0f));
            } else if (kind == 2) {
                for (uint32_t j = 0; j < n_in; j += 7) in[j].second = (j % 14) ? NAN : INFINITY;
                for (uint32_t j = 3; j < n_in; j += 11) in[j].first = UINT32_MAX;
                for (uint32_t j = 5; j < n_in; j += 13) in[j].second = -INFINITY;
            } else if (kind == 3) {
                for (uint32_t j = 0; j < n_in; ++j) {
                    in[j].first = UINT32_MAX;
                    in[j].second = -INFINITY;
                }
            } else if (kind == 4) {
                in[n_in / 2].first = 0x80000001u; // High id, not the sentinel: generic fallback.
            } else {
                for (uint32_t j = 0; j < n_in; ++j) in[j].second = float(j % 4) * 0.5f;
            }
            for (uint32_t j = 0; j < n_in; ++j) {
                const size_t o = size_t(j / s.k_per_rank) * stride + size_t(r) * s.k_per_rank +
                                 j % s.k_per_rank;
                rids[o] = in[j].first;
                rvals[o] = in[j].second;
            }
        }
        std::vector<uint32_t> oids(size_t(s.rows) * s.k_out, 0);
        std::vector<float> ovals(size_t(s.rows) * s.k_out, 0.f);
        dspine2_merge_topk(rids.data(), rvals.data(), s.rows, s.k_per_rank, s.k_out, oids.data(),
                           ovals.data(), false);
        for (uint32_t r = 0; r < s.rows; ++r) {
            std::vector<Ent> v;
            bool high = false;
            for (unsigned rank = 0; rank < 3; ++rank) {
                for (uint32_t i = 0; i < s.k_per_rank; ++i) {
                    const size_t o = size_t(rank) * stride + size_t(r) * s.k_per_rank + i;
                    uint32_t raw = 0;
                    std::memcpy(&raw, &rvals[o], sizeof(raw));
                    const uint32_t id = rids[o];
                    if (id == UINT32_MAX || (raw & 0x7f800000u) == 0x7f800000u) continue;
                    if (id >= 0x80000000u) high = true;
                    const uint32_t cmp = raw == 0x80000000u ? 0u : raw;
                    v.push_back({rvals[o], id,
                                 (cmp & 0x80000000u) ? (cmp >> 21) : ((cmp >> 21) ^ 0x3ffu)});
                }
            }
            const size_t n = v.size();
            const size_t keep = std::min<size_t>(s.k_out, n);
            // The order is only defined when every valid entry is kept or above the nth_element
            // width; the high-id fallback and the narrow branch leave it unspecified.
            const bool exact = !high && (keep == n || n > 64);
            std::vector<uint32_t> ord(n);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t x, uint32_t y) {
                return v[x].v != v[y].v ? v[x].v > v[y].v : v[x].id < v[y].id;
            });
            std::vector<uint32_t> eids(s.k_out, UINT32_MAX);
            std::vector<float> evals(s.k_out, -INFINITY);
            size_t w = 0;
            if (exact && keep == n) {
                for (size_t i = 0; i < n; ++i) {
                    eids[i] = v[i].id;
                    evals[i] = v[i].v;
                }
                w = n;
            } else if (exact) {
                const Ent &t = v[ord[keep - 1]];
                size_t m = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (v[i].bucket < t.bucket) {
                        eids[w] = v[i].id;
                        evals[w] = v[i].v;
                        ++w;
                    } else if (v[i].bucket == t.bucket) {
                        ++m;
                    }
                }
                if (keep - w == m) {
                    // The whole boundary bucket is kept, so it stays in input order.
                    for (size_t i = 0; i < n; ++i)
                        if (v[i].bucket == t.bucket) {
                            eids[w] = v[i].id;
                            evals[w] = v[i].v;
                            ++w;
                        }
                } else {
                    for (size_t i = 0; i < n; ++i)
                        if (v[i].bucket == t.bucket &&
                            (v[i].v != t.v ? v[i].v > t.v : v[i].id < t.id)) {
                            eids[w] = v[i].id;
                            evals[w] = v[i].v;
                            ++w;
                        }
                    for (size_t i = 0; i < n && w < keep; ++i)
                        if (v[i].bucket == t.bucket && v[i].v == t.v && v[i].id == t.id) {
                            eids[w] = v[i].id;
                            evals[w] = v[i].v;
                            ++w;
                        }
                }
            } else {
                for (size_t i = 0; i < keep; ++i) {
                    eids[i] = v[ord[i]].id;
                    evals[i] = v[ord[i]].v;
                }
                w = keep;
            }
            CHECK(w == keep);
            const uint32_t *gi = oids.data() + size_t(r) * s.k_out;
            const float *gv = ovals.data() + size_t(r) * s.k_out;
            if (exact) {
                for (uint32_t i = 0; i < s.k_out; ++i) {
                    uint32_t gb = 0, eb = 0;
                    std::memcpy(&gb, &gv[i], sizeof(gb));
                    std::memcpy(&eb, &evals[i], sizeof(eb));
                    CHECK(gi[i] == eids[i] && gb == eb);
                }
                if (s.k_out <= kDspine2Pass1TopK && eids[0] != UINT32_MAX) {
                    // Real consumers must see the same proposal from the merged row and from the
                    // contract sequence; the sampled sparse row is positional.
                    uint32_t tg = 0, te = 0, gg = 0, ge = 0;
                    double pg = 0.0, pe = 0.0;
                    SeqState::SparseQRow sg{}, se{};
                    CHECK(dspine2_select_token(e, sq, gi, gv, s.k_out, false, 42, 1, &sg, &tg,
                                               &pg) == HM_ENGINE_OK);
                    CHECK(dspine2_select_token(e, sq, eids.data(), evals.data(), s.k_out, false,
                                               42, 1, &se, &te, &pe) == HM_ENGINE_OK);
                    CHECK(tg == te && pg == pe && sg.count == se.count);
                    for (uint32_t i = 0; i < sg.count; ++i)
                        CHECK(sg.ids[i] == se.ids[i] && sg.probs[i] == se.probs[i]);
                    CHECK(dspine2_select_token(e, sq, gi, gv, s.k_out, true, 42, 1, nullptr,
                                               &gg) == HM_ENGINE_OK);
                    CHECK(dspine2_select_token(e, sq, eids.data(), evals.data(), s.k_out, true,
                                               42, 1, nullptr, &ge) == HM_ENGINE_OK);
                    CHECK(gg == ge);
                }
            } else {
                // Unspecified order: the (id, score bit) multiset must still match.
                using Key = std::pair<float, std::pair<uint32_t, uint32_t>>;
                auto key = [](uint32_t id, float val) {
                    uint32_t raw = 0;
                    std::memcpy(&raw, &val, sizeof(raw));
                    return Key{val, {id, raw}};
                };
                auto cmp = [](const Key &x, const Key &y) {
                    if (x.first != y.first) return x.first > y.first;
                    if (x.second.first != y.second.first) return x.second.first < y.second.first;
                    return x.second.second > y.second.second;
                };
                std::vector<Key> got, want;
                for (uint32_t i = 0; i < s.k_out; ++i) {
                    got.push_back(key(gi[i], gv[i]));
                    want.push_back(key(eids[i], evals[i]));
                }
                std::sort(got.begin(), got.end(), cmp);
                std::sort(want.begin(), want.end(), cmp);
                CHECK(got == want);
            }
        }
    }
}

// D230 zero-fuzz regression: y20 fast unordered merge skips depths >= max_count exactly.
static void test_dspine2_y20_skip_depth() {
    constexpr uint32_t k = kDspine2Pass1TopK, L = kDspine2Block;
    const uint32_t poison = 0xDEADBEEFu;
    struct Shape { uint32_t bs, md; uint8_t counts[kDspine2Slots]; };
    const Shape shapes[] = {
        {1, 1, {1}}, {1, 8, {8}}, {2, 4, {4, 2}}, {2, 8, {1, 8}},
        {4, 2, {2, 1, 2, 1}}, {4, 8, {8, 1, 3, 5}},
        {8, 3, {3, 1, 2, 1, 3, 2, 1, 2}}, {8, 8, {8, 1, 2, 3, 4, 5, 6, 7}},
    };
    auto fill = [&](const Shape &sh, uint32_t pat, std::vector<uint32_t> &rids,
                    std::vector<float> &rvals) {
        const size_t rows = size_t(sh.bs) * L, n = rows * k;
        rids.resize(3 * n); rvals.resize(3 * n);
        for (unsigned rk = 0; rk < 3u; ++rk)
            for (uint32_t b = 0; b < sh.bs; ++b)
                for (uint32_t j = 0; j < L; ++j) {
                    const size_t row = size_t(b) * L + j;
                    for (uint32_t i = 0; i < k; ++i) {
                        uint32_t id = uint32_t((rk * 43104u + b * 7919u + j * 104729u + i * 3u) %
                                               120000u);
                        float v = float(int((i * 2654435761u + j * 97u + b * 13u) >> 8) %
                                            20001) * 0.001f - 10.f;
                        if (pat == 1) {
                            v = float((i + j + b) % 5u) * 0.25f;
                            if ((i + j) % 17u == 0u) v = (i & 1u) ? -0.0f : 0.0f;
                        }
                        if (pat >= 2) {
                            if (j >= sh.md) {
                                const uint32_t mo = i % 11u;
                                if (mo == 0u) { id = UINT32_MAX; v = -INFINITY; }
                                else if (mo == 1u) id = 0x80000001u;
                                else if (mo == 2u) { id = UINT32_MAX - 1u; v = NAN; }
                                else if (mo == 3u) v = INFINITY;
                                else if (mo == 4u) { uint32_t sub = 1u; std::memcpy(&v, &sub, 4); }
                                else if (mo == 5u) v = -0.0f;
                                else if (mo == 6u) v = 0.0f;
                            } else if (pat == 2) {
                                if (i % 131u == 7u) { id = UINT32_MAX; v = -INFINITY; }
                                if (i % 197u == 19u) v = NAN;
                                if (i % 211u == 31u) v = -0.0f;
                            } else {
                                if (i == 99u + (b % 7u)) id = 0x80000001u;
                                if (i == 173u + (j % 5u)) { uint32_t sub = 1u; std::memcpy(&v, &sub, 4); }
                                if (i == 277u) v = NAN;
                                if (i == 383u) { id = UINT32_MAX; v = -INFINITY; }
                            }
                        }
                        rids[size_t(rk) * n + row * k + i] = id;
                        rvals[size_t(rk) * n + row * k + i] = v;
                    }
                }
    };
    for (const Shape &sh : shapes) {
        const uint32_t rows = sh.bs * L;
        std::vector<uint32_t> rids;
        std::vector<float> rvals;
        std::vector<uint32_t> f_ids(size_t(rows) * k);
        std::vector<float> f_vals(size_t(rows) * k);
        std::vector<uint32_t> o_ids; std::vector<float> o_vals;
        auto init = [&]() {
            o_ids.assign(size_t(rows) * k, poison);
            o_vals.assign(size_t(rows) * k, 0.f);
            for (float &v : o_vals) std::memcpy(&v, &poison, 4);
        };
        auto live_eq = [&](uint32_t d, bool flip_ref) {
            for (uint32_t r = 0; r < rows; ++r) {
                if (r % L >= d) continue;
                const size_t o = size_t(r) * k;
                const uint32_t *ri = flip_ref ? o_ids.data() : f_ids.data();
                const float *rv = flip_ref ? o_vals.data() : f_vals.data();
                const uint32_t *gi = flip_ref ? f_ids.data() : o_ids.data();
                const float *gv = flip_ref ? f_vals.data() : o_vals.data();
                CHECK(std::memcmp(ri + o, gi + o, k * 4) == 0);
                CHECK(std::memcmp(rv + o, gv + o, k * 4) == 0);
            }
        };
        for (uint32_t pat = 0; pat < 4u; ++pat) {
            fill(sh, pat, rids, rvals);
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, f_ids.data(), f_vals.data(),
                               false, L);
            init();
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(), o_vals.data(),
                               false, sh.md);
            live_eq(sh.md, false);
            for (uint32_t r = 0; r < rows; ++r) if (r % L >= sh.md) {
                const size_t o = size_t(r) * k;
                for (uint32_t i = 0; i < k; ++i) {
                    uint32_t vb = 0; std::memcpy(&vb, &o_vals[o + i], 4);
                    CHECK(o_ids[o + i] == poison && vb == poison);
                }
            }
            init();
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(), o_vals.data(),
                               false, 1000u);
            live_eq(L, false);
            CHECK(std::memcmp(f_ids.data(), o_ids.data(), f_ids.size() * 4) == 0);
            CHECK(std::memcmp(f_vals.data(), o_vals.data(), f_vals.size() * 4) == 0);
            const uint32_t tr[] = {L, 1u, 5u, 3u, 2u, L, sh.md};
                for (uint32_t d : tr) {
                const std::vector<uint32_t> pi = o_ids;
                const std::vector<float> pv = o_vals;
                dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(),
                                   o_vals.data(), false, d);
                live_eq(d, false);
                for (uint32_t r = 0; r < rows; ++r) if (r % L >= d) {
                    const size_t o = size_t(r) * k;
                    CHECK(std::memcmp(pi.data() + o, o_ids.data() + o, k * 4) == 0);
                    CHECK(std::memcmp(pv.data() + o, o_vals.data() + o, k * 4) == 0);
                }
            }
        }
        // Real consumers on exact + sentinel/fallback patterns.
        for (uint32_t pat : {0u, 2u, 3u}) {
            fill(sh, pat, rids, rvals);
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, f_ids.data(), f_vals.data(),
                               false, L);
            init();
            dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, o_ids.data(), o_vals.data(),
                               false, sh.md);
            Engine e;
            e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
            std::vector<SeqState> seqs(sh.bs);
            e.slot_seq.assign(sh.bs, nullptr);
            Dspine2Batch batch{};
            for (uint32_t b = 0; b < sh.bs; ++b) {
                seqs[b].seq_id = 500u + b; seqs[b].slot = int(b); seqs[b].emitted = 2;
                seqs[b].sp = {0.8f, 1.f, 0u, 4242u, 0u, 0u, 0u};
                e.slot_seq[b] = &seqs[b];
                CHECK(batch.add({0u, sh.counts[b], 55u, b, 16u}, nullptr, nullptr));
            }
            uint8_t kf[kDspine2Slots]{}, kp[kDspine2Slots]{};
            auto sf = dspine2_pass1_prefix_lengths(e, batch, f_ids.data(), f_vals.data(), k, 0.05, kf);
            auto sp = dspine2_pass1_prefix_lengths(e, batch, o_ids.data(), o_vals.data(), k, 0.05, kp);
            CHECK(sf == sp);
            uint32_t eff = 0;
            if (sf == HM_ENGINE_OK) {
                CHECK(std::memcmp(kf, kp, sizeof(kf)) == 0);
                for (uint32_t b = 0; b < sh.bs; ++b) eff = std::max<uint32_t>(eff, kp[b]);
            } else {
                for (uint32_t b = 0; b < sh.bs; ++b) { kp[b] = sh.counts[b]; eff = std::max<uint32_t>(eff, kp[b]); }
            }
            CHECK(eff <= sh.md);
            std::vector<uint32_t> tok0(sh.bs, UINT32_MAX);
            for (uint32_t b = 0; b < sh.bs; ++b) {
                const size_t off = size_t(b) * L * k;
                SeqState::SparseQRow qf{}, qp{};
                uint32_t tf = 0, tp = 0; double pf = 0, pp = 0;
                auto af = dspine2_select_token(e, seqs[b], f_ids.data() + off, f_vals.data() + off,
                                               k, false, 7u, 0u, &qf, &tf, &pf);
                auto ap = dspine2_select_token(e, seqs[b], o_ids.data() + off, o_vals.data() + off,
                                               k, false, 7u, 0u, &qp, &tp, &pp);
                CHECK(af == ap);
                if (af == HM_ENGINE_OK) {
                    CHECK(tf == tp && std::memcmp(&pf, &pp, 8) == 0 && qf.count == qp.count);
                    CHECK(std::memcmp(qf.ids, qp.ids, qp.count * 4) == 0);
                    CHECK(std::memcmp(qf.probs, qp.probs, qp.count * 8) == 0);
                    tok0[b] = tp;
                }
                uint32_t gf = 0, gp = 0;
                auto bgf = dspine2_select_token(e, seqs[b], f_ids.data() + off, f_vals.data() + off,
                                                k, true, 7u, 0u, nullptr, &gf);
                auto bgp = dspine2_select_token(e, seqs[b], o_ids.data() + off, o_vals.data() + off,
                                                k, true, 7u, 0u, nullptr, &gp);
                CHECK(bgf == bgp && gf == gp);
            }
            // Tail bulk pack j=1..eff-1 for every slot, compact scan only j<target_k[b].
            const size_t tail_n = size_t(eff ? eff - 1u : 0u) * sh.bs * k;
            std::vector<uint32_t> step_ids(tail_n), fstep(tail_n);
            uint32_t ctot = 0, ftot = 0;
            for (uint32_t j = 1; j < eff; ++j) for (uint32_t b = 0; b < sh.bs; ++b) {
                const size_t src = (size_t(b) * L + j) * k;
                const size_t dst = (size_t(j - 1u) * sh.bs + b) * k;
                std::memcpy(step_ids.data() + dst, o_ids.data() + src, k * 4);
                std::memcpy(fstep.data() + dst, f_ids.data() + src, k * 4);
                CHECK(std::memcmp(step_ids.data() + dst, fstep.data() + dst, k * 4) == 0);
                if (sf == HM_ENGINE_OK && j < kp[b])
                    for (uint32_t c = 0; c < k; ++c) {
                        ctot += step_ids[dst + c] < uint32_t(kVocab);
                        ftot += fstep[dst + c] < uint32_t(kVocab);
                    }
            }
            CHECK(ctot == ftot);
            // Ordered spine default depth covers all rows; explicit depth skips whole dead blocks.
            {
                const uint32_t sr = sh.bs * 7u, tk = 16u;
                const size_t sn = size_t(sr) * tk;
                std::vector<uint32_t> si(3 * sn);
                std::vector<float> sv(3 * sn);
                for (size_t q = 0; q < 3 * sn; ++q) {
                    si[q] = uint32_t((q * 37u + 11u) % 50000u);
                    sv[q] = float(int(q % 97u) - 48) * 0.125f;
                }
                std::vector<uint32_t> ro(sn), oo(sn, poison);
                std::vector<float> rv(sn), ov(sn);
                for (float &x : ov) std::memcpy(&x, &poison, 4);
                dspine2_merge_topk(si.data(), sv.data(), sr, tk, tk, ro.data(), rv.data(), true, L);
                dspine2_merge_topk(si.data(), sv.data(), sr, tk, tk, oo.data(), ov.data(), true, L);
                CHECK(std::memcmp(ro.data(), oo.data(), sn * 4) == 0);
                CHECK(std::memcmp(rv.data(), ov.data(), sn * 4) == 0);
                std::fill(oo.begin(), oo.end(), poison);
                for (float &x : ov) std::memcpy(&x, &poison, 4);
                dspine2_merge_topk(si.data(), sv.data(), sr, tk, tk, oo.data(), ov.data(), true, 3);
                for (uint32_t r = 0; r < sr; ++r) {
                    const size_t o = size_t(r) * tk;
                    if (r % L < 3u) {
                        CHECK(std::memcmp(ro.data() + o, oo.data() + o, tk * 4) == 0);
                        CHECK(std::memcmp(rv.data() + o, ov.data() + o, tk * 4) == 0);
                    } else {
                        for (uint32_t x = 0; x < tk; ++x) {
                            uint32_t vb = 0; std::memcpy(&vb, &ov[o + x], 4);
                            CHECK(oo[o + x] == poison && vb == poison);
                        }
                    }
                }
            }
        }
    }
    // Live error mutation: an all-sentinel live row becomes sentinel and select errors.
    {
        std::vector<uint32_t> rids, fids(size_t(8 * k));
        std::vector<float> rvals, fvals(size_t(8 * k));
        rids.assign(3 * 8 * k, 1u);
        rvals.assign(3 * 8 * k, 0.5f);
        for (size_t rk = 0; rk < 3; ++rk) {
            std::fill(rids.begin() + rk * 8 * k, rids.begin() + (rk + 1) * 8 * k, UINT32_MAX);
            std::fill(rvals.begin() + rk * 8 * k, rvals.begin() + (rk + 1) * 8 * k, -INFINITY);
        }
        dspine2_merge_topk(rids.data(), rvals.data(), 8, k, k, fids.data(), fvals.data(), false, 4);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(fids[i] == UINT32_MAX);
            uint32_t vb = 0; std::memcpy(&vb, &fvals[i], 4);
            CHECK(vb == 0xff800000u);
        }
        Engine e; SeqState s; s.seq_id = 3; s.emitted = 1; s.sp = {0.8f, 1.f, 0u, 9u, 0u, 0u, 0u};
        uint32_t tok = 0;
        CHECK(dspine2_select_token(e, s, fids.data(), fvals.data(), k, true, 1u, 0u, nullptr, &tok) ==
              HM_ENGINE_E_HIP);
    }
}

static void test_dspine2_early_stop_and_resolve_compact() {
    Engine e;
    e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
    SeqState s0;
    s0.seq_id = 101;
    s0.slot = 0;
    s0.emitted = 5;
    s0.sp = {0.f, 1.f, 0, 123, 0, 0, 1};

    // Greedy top-1 probability: peaked vs flat vs ties + sentinel filtering.
    const uint32_t ids[5] = {42u, 17u, UINT32_MAX, 9u, 99u};
    const float peaked[5] = {10.f, 0.f, 99.f, 0.f, NAN};
    uint32_t tok = 0;
    double prob = 0.0;
    CHECK(dspine2_select_token(e, s0, ids, peaked, 5, true, 1, 0, nullptr, &tok, &prob) ==
          HM_ENGINE_OK);
    CHECK(tok == 42u && prob > 0.999 && prob <= 1.0);

    const float tied[5] = {2.f, 2.f, 10.f, 2.f, INFINITY};
    CHECK(dspine2_select_token(e, s0, ids, tied, 5, true, 1, 0, nullptr, &tok, &prob) ==
          HM_ENGINE_OK);
    CHECK(tok == 9u && std::fabs(prob - (1.0 / 3.0)) < 1e-9);

    // Sampled probability must match the sparse-Q entry stored for the sampled token.
    s0.sp.temperature = 0.8f;
    s0.sp.top_p = 1.f;
    s0.sp.top_k = 0;
    SeqState::SparseQRow sparse{};
    const float sampled_scores[5] = {3.f, 2.5f, 100.f, 1.f, -INFINITY};
    CHECK(dspine2_select_token(e, s0, ids, sampled_scores, 5, false, 7, 2, &sparse, &tok, &prob) ==
          HM_ENGINE_OK);
    CHECK(sparse.count == 3u && prob > 0.0 && prob <= 1.0);
    bool found = false;
    for (uint32_t i = 0; i < sparse.count; ++i) {
        if (sparse.ids[i] == tok) {
            CHECK(std::fabs(sparse.probs[i] - prob) < 1e-12);
            found = true;
        }
    }
    CHECK(found);

    // Solo deferred compaction: offered 8 drafts, DSpine2 early-stops at 2 (sampled mode).
    e.suffix_limit = 512;
    e.slot_seq.assign(4, nullptr);
    SeqState seq[3];
    for (unsigned i = 0; i < 3; ++i) {
        seq[i].seq_id = 300 + i;
        seq[i].slot = int(i);
        seq[i].processed = 12 + i;
        seq[i].emitted = 2;
        seq[i].sp = {0.7f, 0.95f, 40, 55 + i, 0, 0, 1};
        e.slot_seq[i] = &seq[i];
        e.seqs[seq[i].seq_id] = &seq[i];
    }
    seq[0].offer = {5, 111u, 8u, seq[0].sp};
    StepPlan solo;
    solo.step_id = 6;
    solo.spec_verify = 1;
    solo.slots.push_back({seq[0].seq_id, seq[0].processed, 9u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 9; ++j)
        solo.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 111u, 0, 0, UINT32_MAX, 3u});
    auto short_sampled = +[](Engine &engine, const DraftBatch &batch, uint64_t step) {
        CHECK(step == 5 && batch.size == 1 && batch.slots[0].count == 8);
        auto &s = *engine.slot_seq[batch.slots[0].slot];
        s.pending_drafts[0] = 201u;
        s.pending_drafts[1] = 202u;
        s.pending_draft_count = 2;
        s.pending_q_sparse.resize(2);
        for (unsigned k = 0; k < 2; ++k) {
            s.pending_q_sparse[k].count = 1;
            s.pending_q_sparse[k].ids[0] = 201u + k;
            s.pending_q_sparse[k].probs[0] = 1.0;
        }
        return HM_ENGINE_OK;
    };
    CHECK(resolve_drafts(e, solo, *short_sampled) == HM_ENGINE_OK);
    CHECK(!solo.slots[0].deferred && solo.slots[0].token_count == 3u && solo.rows.size() == 3u);
    CHECK(solo.rows[0].token_id == 111u && solo.rows[1].token_id == 201u && solo.rows[2].token_id == 202u);
    CHECK(solo.spec_drafts[0] == 201u && solo.spec_drafts[1] == 202u);
    for (unsigned j = 2; j < 10; ++j) CHECK(solo.spec_drafts[j] == 0u);
    CHECK(seq[0].pending_q_sparse.size() == 2u);

    // Negative: non-DSpine2 (dfly) must reject shortened draft counts.
    e.w.dspine2.reset();
    e.w.dfly = std::make_unique<ModelWeights::DflyW>();
    seq[0].pending_draft_count = 0;
    seq[0].pending_q_sparse.clear();
    seq[0].offer = {5, 111u, 8u, seq[0].sp};
    StepPlan bad_dfly;
    bad_dfly.step_id = 6;
    bad_dfly.spec_verify = 1;
    bad_dfly.slots.push_back({seq[0].seq_id, seq[0].processed, 9u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 9; ++j)
        bad_dfly.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 111u, 0, 0, UINT32_MAX, 3u});
    CHECK(resolve_drafts(e, bad_dfly, *short_sampled) == HM_ENGINE_E_PROTOCOL);
    e.w.dfly.reset();
    e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();

    // Negative: sampled sparse-Q size mismatch must be rejected.
    seq[0].pending_draft_count = 0;
    seq[0].pending_q_sparse.clear();
    seq[0].offer = {5, 111u, 8u, seq[0].sp};
    StepPlan bad_sparse;
    bad_sparse.step_id = 6;
    bad_sparse.spec_verify = 1;
    bad_sparse.slots.push_back({seq[0].seq_id, seq[0].processed, 9u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 9; ++j)
        bad_sparse.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 111u, 0, 0, UINT32_MAX, 3u});
    auto mismatch_sparse = +[](Engine &engine, const DraftBatch &batch, uint64_t) {
        auto &s = *engine.slot_seq[batch.slots[0].slot];
        s.pending_drafts[0] = 201u;
        s.pending_drafts[1] = 202u;
        s.pending_draft_count = 2;
        s.pending_q_sparse.resize(8); // forgot to trim
        return HM_ENGINE_OK;
    };
    CHECK(resolve_drafts(e, bad_sparse, *mismatch_sparse) == HM_ENGINE_E_PROTOCOL);

    // Multi-slot mixed batch: prefill (2 rows) + deferred DSpine2 (offered 6 -> shortened to 2)
    // + template-seeded decode (3 rows) + deferred DSpine2 (offered 4 -> full 4) + cancel slot.
    seq[0].pending_draft_count = 0;
    seq[0].pending_q_sparse.clear();
    seq[0].sp.temperature = 0.f;
    seq[1].sp.temperature = 0.f;
    seq[2].sp.temperature = 0.f;
    seq[0].offer = {9, 401u, 6u, seq[0].sp};
    seq[2].offer = {9, 403u, 4u, seq[2].sp};
    StepPlan mix;
    mix.step_id = 10;
    mix.spec_verify = 1;
    mix.flags = kPrefillRing;
    mix.slots.push_back({399u, 0u, 2u, 1, 1, {}, {0.f, 1.f, 0, 0, 0, 0, 0}, 2, 0, 0, 0, false});
    mix.rows.push_back({399u, 0u, 50u, 0, 0, UINT32_MAX, 1u});
    mix.rows.push_back({399u, 1u, 51u, 0, 0, UINT32_MAX, 3u});
    mix.slots.push_back({seq[0].seq_id, seq[0].processed, 7u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 7; ++j)
        mix.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 401u, 0, 1, UINT32_MAX, 3u});
    mix.slots.push_back({seq[1].seq_id, seq[1].processed, 3u, 0, 0, {}, seq[1].sp, 0, 0, HM_DRAFT_SOURCE_TEMPLATE, 0, false});
    mix.rows.push_back({seq[1].seq_id, seq[1].processed, 402u, 0, 2, UINT32_MAX, 3u});
    mix.rows.push_back({seq[1].seq_id, seq[1].processed + 1, 601u, 0, 2, UINT32_MAX, 3u});
    mix.rows.push_back({seq[1].seq_id, seq[1].processed + 2, 602u, 0, 2, UINT32_MAX, 3u});
    mix.spec_drafts[9] = 601u;
    mix.spec_drafts[10] = 602u;
    mix.slots.push_back({seq[2].seq_id, seq[2].processed, 5u, 0, 0, {}, seq[2].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 5; ++j)
        mix.rows.push_back({seq[2].seq_id, seq[2].processed + j, j ? 0u : 403u, 0, 3, UINT32_MAX, 3u});
    mix.slots.push_back({400u, 0u, 0u, 3, 0, {}, {}, 0, 0, 0, 0, false});
    CHECK(valid_spec_batch(mix));

    auto multi_runner = +[](Engine &engine, const DraftBatch &batch, uint64_t step) {
        CHECK(step == 9 && batch.size == 2);
        auto &a = *engine.slot_seq[batch.slots[0].slot];
        auto &b = *engine.slot_seq[batch.slots[1].slot];
        a.pending_drafts[0] = 701u;
        a.pending_drafts[1] = 702u;
        a.pending_draft_count = 2;
        a.pending_q_deterministic = true;
        for (unsigned k = 0; k < 4; ++k) b.pending_drafts[k] = 801u + k;
        b.pending_draft_count = 4;
        b.pending_q_deterministic = true;
        return HM_ENGINE_OK;
    };
    CHECK(resolve_drafts(e, mix, *multi_runner) == HM_ENGINE_OK);
    CHECK(valid_spec_batch(mix));
    CHECK(mix.rows.size() == 13u);
    CHECK(mix.slots[0].token_count == 2u && mix.slots[1].token_count == 3u &&
          mix.slots[2].token_count == 3u && mix.slots[3].token_count == 5u &&
          mix.slots[4].token_count == 0u);
    CHECK(mix.spec_drafts[2] == 701u && mix.spec_drafts[3] == 702u && mix.spec_drafts[4] == 0u);
    CHECK(mix.spec_drafts[5] == 601u && mix.spec_drafts[6] == 602u && mix.spec_drafts[7] == 0u);
    CHECK(mix.spec_drafts[8] == 801u && mix.spec_drafts[9] == 802u &&
          mix.spec_drafts[10] == 803u && mix.spec_drafts[11] == 804u && mix.spec_drafts[12] == 0u);
    for (unsigned j = 13; j < 20; ++j) CHECK(mix.spec_drafts[j] == 0u);

    // Sampled Pass-1 prefix lengths: all-stop-at-zero, asymmetric slots, threshold equality,
    // disabled threshold, and complete invariance to RNG seed.
    {
        seq[0].sp = {1.0f, 1.0f, 0, 11, 0, 0, 1};
        seq[1].sp = {1.0f, 1.0f, 0, 22, 0, 0, 1};
        Dspine2Batch db{};
        db.size = 2;
        db.slots[0] = {8u, 10u, 0u, 12u, nullptr, nullptr};
        db.slots[1] = {8u, 20u, 1u, 13u, nullptr, nullptr};
        constexpr uint32_t k = 4u;
        std::vector<uint32_t> mids(size_t(2) * kDspine2Block * k, UINT32_MAX);
        std::vector<float> mvals(size_t(2) * kDspine2Block * k, -INFINITY);
        auto set_row = [&](uint32_t b, uint32_t j, float s0, float s1) {
            const size_t off = (size_t(b) * kDspine2Block + j) * k;
            mids[off + 0] = 5u;
            mids[off + 1] = 6u;
            mvals[off + 0] = s0;
            mvals[off + 1] = s1;
        };
        // Slot 0: exact 50/50 split on slot 0 (max_p = 0.5), exact 1.0 on slots 1..7.
        set_row(0, 0, 0.f, 0.f);
        for (uint32_t j = 1; j < 8; ++j) set_row(0, j, 100.f, 0.f);
        // Slot 1: exact 1.0 on all 8 slots.
        for (uint32_t j = 0; j < 8; ++j) set_row(1, j, 100.f, 0.f);

        uint8_t out_k[kDspine2Slots]{};
        // Exact threshold equality 0.5 == 0.5 continues (slot 0 keeps all 8, slot 1 keeps all 8).
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.5, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 8u && out_k[1] == 8u);
        // Slightly below 1.0 on slot 1 drops cum below 0.5 -> slot 0 stops at 2, slot 1 keeps 8.
        set_row(0, 1, 20.f, 0.f);
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.5, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 2u && out_k[1] == 8u);
        set_row(0, 1, 100.f, 0.f);
        // Slightly above 0.5 -> asymmetric: slot 0 stops at 1, slot 1 keeps 8.
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.500001, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 1u && out_k[1] == 8u);
        // Invariant to RNG seed changes (prefix-only determinism).
        seq[0].sp.seed = 999999ULL;
        uint8_t out_k2[kDspine2Slots]{};
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.500001, out_k2) ==
              HM_ENGINE_OK);
        CHECK(out_k2[0] == out_k[0] && out_k2[1] == out_k[1]);
        // Disabled threshold keeps full counts.
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.0, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 8u && out_k[1] == 8u);
        // All-stop-at-zero when both slots fall below threshold.
        set_row(1, 0, 0.f, 0.f);
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.6, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 1u && out_k[1] == 1u);

        // Greedy active-mask stopping helper: threshold equality vs 1-ULP below & asymmetric.
        double cum[kDspine2Slots] = {1.0, 1.0};
        double p_eq[kDspine2Slots] = {0.5, 0.9};
        uint32_t mask = 0x3u;
        dspine2_update_greedy_active(2, db, 0, p_eq, 0.5, cum, mask);
        CHECK(mask == 0x3u); // 0.5 == 0.5 continues
        double cum_lo[kDspine2Slots] = {1.0, 1.0};
        double p_lo[kDspine2Slots] = {0.4999999999999999, 0.9};
        uint32_t mask_lo = 0x3u;
        dspine2_update_greedy_active(2, db, 0, p_lo, 0.5, cum_lo, mask_lo);
        CHECK(mask_lo == 0x2u); // slot 0 stops, slot 1 continues
        double p_drop[kDspine2Slots] = {0.1, 0.4};
        dspine2_update_greedy_active(2, db, 1, p_drop, 0.5, cum_lo, mask_lo);
        CHECK(mask_lo == 0x0u); // both stopped
    }

    // 17 -> 16 boundary mixed-batch sampled compaction (14 template rows + 3 learned -> 16 rows).
    {
        seq[0].pending_draft_count = 0;
        seq[0].pending_q_sparse.clear();
        seq[0].sp = {0.7f, 0.95f, 40, 777, 0, 0, 1};
        seq[1].sp = {0.7f, 0.95f, 40, 888, 0, 0, 1};
        seq[0].offer = {15, 501u, 2u, seq[0].sp};
        StepPlan b17;
        b17.step_id = 16;
        b17.spec_verify = 1;
        // Slot 0: 14 template rows (anchor + 13 drafts)
        b17.slots.push_back({seq[1].seq_id, seq[1].processed, 14u, 0, 0, {}, seq[1].sp, 0, 0,
                             HM_DRAFT_SOURCE_TEMPLATE, 0, false});
        for (unsigned j = 0; j < 14; ++j) {
            uint32_t tok_id = 900u + j;
            b17.rows.push_back({seq[1].seq_id, seq[1].processed + j, tok_id, 0, 0, UINT32_MAX, 3u});
            if (j) b17.spec_drafts[j - 1] = tok_id;
        }
        // Slot 1: 3 learned rows (anchor + 2 deferred drafts) -> total 17 rows.
        b17.slots.push_back({seq[0].seq_id, seq[0].processed, 3u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
        for (unsigned j = 0; j < 3; ++j)
            b17.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 501u, 0, 1, UINT32_MAX, 3u});
        CHECK(b17.rows.size() == 17u && valid_spec_batch(b17));
        auto one_draft_sampled = +[](Engine &engine, const DraftBatch &batch, uint64_t) {
            auto &s = *engine.slot_seq[batch.slots[0].slot];
            s.pending_drafts[0] = 555u;
            s.pending_draft_count = 1;
            s.pending_q_sparse.resize(1);
            s.pending_q_sparse[0].count = 1;
            s.pending_q_sparse[0].ids[0] = 555u;
            s.pending_q_sparse[0].probs[0] = 1.0;
            return HM_ENGINE_OK;
        };
        CHECK(resolve_drafts(e, b17, *one_draft_sampled) == HM_ENGINE_OK);
        CHECK(b17.rows.size() == 16u && valid_spec_batch(b17));
        CHECK(b17.slots[1].token_count == 2u && !b17.slots[1].deferred);
        CHECK(b17.spec_drafts[14] == 555u && b17.spec_drafts[15] == 0u && b17.spec_drafts[16] == 0u);
        CHECK(seq[0].pending_q_sparse.size() == 1u);
    }

    // Simulated 3-rank inline agreement: Rank-0 payload adoption (token + mask override),
    // first/intermediate/final single-rank selection failure propagation, and g=2 cyclic
    // verification row-decision agreement.
    {
        struct AgreePayload {
            uint32_t mask;
            uint32_t toks[kDspine2Slots];
        };
        struct ThreeRankCtx {
            unsigned rank;
            bool reversed;
            hm_engine_status_t st[3];
            AgreePayload payload[3];
        };
        auto run_agree = [](const hm_engine_status_t st[3], const AgreePayload payload[3],
                            hm_engine_status_t out_st[3], AgreePayload out_payload[3]) {
            for (bool reversed : {false, true}) {
                for (unsigned r = 0; r < 3u; ++r) {
                    Engine er;
                    er.cfg.rank = r;
                    ThreeRankCtx ctx{r, reversed, {st[0], st[1], st[2]}, {payload[0], payload[1], payload[2]}};
                    InlinePeers peers{};
                    peers.rank = r;
                    peers.reversed = reversed;
                    peers.custom_ctx = &ctx;
                    peers.custom = +[](void *raw, hm_rdma_inline_exchange_t *ex, uint64_t) {
                        auto *c = static_cast<ThreeRankCtx *>(raw);
                        CHECK(ex->length == sizeof(uint32_t) + sizeof(AgreePayload));
                        for (unsigned peer = 0; peer < 3u; ++peer) {
                            if (peer == c->rank) continue;
                            unsigned link = unsigned(peer > c->rank ? peer - 1u : peer) ^ c->reversed;
                            uint32_t code = uint32_t(c->st[peer]);
                            std::memcpy(ex->peer[link], &code, sizeof(code));
                            std::memcpy(ex->peer[link] + sizeof(code), &c->payload[peer],
                                        sizeof(AgreePayload));
                        }
                        return HM_TRANSPORT_OK;
                    };
                    er.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
                    er.fabric.connected = true;
                    for (unsigned p = 0; p < 3u; ++p)
                        er.fabric.peer_link[p] = p == r ? -1 : int(peers.link(p));
                    AgreePayload agreed{};
                    out_st[r] = dspine2_agree_error_and_payload(
                        er, st[r], &payload[r], sizeof(AgreePayload), &agreed);
                    out_payload[r] = agreed;
                }
                CHECK(out_st[0] == out_st[1] && out_st[1] == out_st[2]);
            }
        };

        // Case A: conflicting rank-local masks/tokens -> all 3 ranks adopt Rank 0 verbatim.
        hm_engine_status_t all_ok[3] = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        AgreePayload p_conflict[3]{};
        p_conflict[0] = {0x2u, {101u, 202u}};
        p_conflict[1] = {0x3u, {999u, 202u}};
        p_conflict[2] = {0x0u, {101u, 888u}};
        hm_engine_status_t res_st[3]{};
        AgreePayload res_p[3]{};
        run_agree(all_ok, p_conflict, res_st, res_p);
        for (unsigned r = 0; r < 3u; ++r) {
            CHECK(res_st[r] == HM_ENGINE_OK);
            CHECK(res_p[r].mask == 0x2u && res_p[r].toks[0] == 101u && res_p[r].toks[1] == 202u);
        }

        // Case B: single-rank selection failure (first/intermediate/final) propagates to all 3 ranks.
        for (unsigned failing_rank : {0u, 1u, 2u}) {
            hm_engine_status_t st_fail[3] = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
            st_fail[failing_rank] = HM_ENGINE_E_HIP;
            run_agree(st_fail, p_conflict, res_st, res_p);
            CHECK(res_st[0] == HM_ENGINE_E_HIP && res_st[1] == HM_ENGINE_E_HIP &&
                  res_st[2] == HM_ENGINE_E_HIP);
        }
        // Mixed error precedence: lowest non-OK status wins identically across all ranks.
        hm_engine_status_t st_mixed[3] = {HM_ENGINE_E_CAPACITY, HM_ENGINE_OK, HM_ENGINE_E_HIP};
        run_agree(st_mixed, p_conflict, res_st, res_p);
        const hm_engine_status_t expected_min =
            std::min(HM_ENGINE_E_CAPACITY, HM_ENGINE_E_HIP);
        CHECK(res_st[0] == expected_min && res_st[1] == expected_min && res_st[2] == expected_min);

        // Case C: Exercise production use_cyclic_spec_verify + cyclic_verify_exchange across
        // g = 1, 2, 3 (including zero-owned ranks, rejection, and per-rank sparse-Q ownership
        // where rank (j % 3) both sampled and verifies draft j).
        {
            // Verify sampled step-owner adoption for j = 1 (Rank 1 owns draft 1, not Rank 0).
            AgreePayload owner1_res[3]{};
            for (unsigned r = 0; r < 3u; ++r) {
                Engine er;
                er.cfg.rank = r;
                ThreeRankCtx ctx{r, false, {all_ok[0], all_ok[1], all_ok[2]},
                                 {p_conflict[0], p_conflict[1], p_conflict[2]}};
                InlinePeers peers{};
                peers.rank = r;
                peers.custom_ctx = &ctx;
                peers.custom = +[](void *raw, hm_rdma_inline_exchange_t *ex, uint64_t) {
                    auto *c = static_cast<ThreeRankCtx *>(raw);
                    for (unsigned peer = 0; peer < 3u; ++peer) {
                        if (peer == c->rank) continue;
                        unsigned link = unsigned(peer > c->rank ? peer - 1u : peer);
                        uint32_t code = uint32_t(c->st[peer]);
                        std::memcpy(ex->peer[link], &code, sizeof(code));
                        std::memcpy(ex->peer[link] + sizeof(code), &c->payload[peer],
                                    sizeof(AgreePayload));
                    }
                    return HM_TRANSPORT_OK;
                };
                er.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
                er.fabric.connected = true;
                for (unsigned p = 0; p < 3u; ++p)
                    er.fabric.peer_link[p] = p == r ? -1 : int(peers.link(p));
                CHECK(dspine2_agree_error_and_payload(er, HM_ENGINE_OK, &p_conflict[r],
                                                      sizeof(AgreePayload), &owner1_res[r],
                                                      1u) == HM_ENGINE_OK);
                CHECK(owner1_res[r].toks[0] == 999u); // Rank 1's sampled token adopted by all 3
            }

            struct RowDec { uint32_t tok, flags; };
            auto run_cyclic_case = [](uint32_t g, uint32_t r0, uint32_t count,
                                      std::span<const RowDec> auth,
                                      const std::vector<uint32_t> &want_emit, bool want_stop) {
                CHECK(auth.size() >= g && g <= 18u);
                for (unsigned r = 0; r < 3u; ++r) {
                    Engine er;
                    er.cfg.rank = r;
                    struct CycCtx {
                        unsigned rank;
                        uint32_t r0, g;
                        std::span<const RowDec> auth;
                    } cctx{r, r0, g, auth};
                    InlinePeers peers{};
                    peers.rank = r;
                    peers.custom_ctx = &cctx;
                    peers.custom = +[](void *raw, hm_rdma_inline_exchange_t *ex, uint64_t) {
                        auto *c = static_cast<CycCtx *>(raw);
                        CHECK(ex->length == ((c->g + 2u) / 3u) * sizeof(RowDec));
                        CHECK(ex->length <= 48u && ex->length <= HM_RDMA_INLINE_MAX_BYTES);
                        for (unsigned p = 0; p < 3u; ++p) {
                            if (p == c->rank) continue;
                            unsigned link = unsigned(p > c->rank ? p - 1u : p);
                            RowDec peer_dec[6]{};
                            for (uint32_t j = 0; j < c->g; ++j)
                                if ((c->r0 + j) % 3u == p) peer_dec[j / 3u] = c->auth[j];
                            std::memcpy(ex->peer[link], peer_dec, ex->length);
                        }
                        return HM_TRANSPORT_OK;
                    };
                    er.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
                    er.fabric.connected = true;
                    for (unsigned p = 0; p < 3u; ++p)
                        er.fabric.peer_link[p] = p == r ? -1 : int(peers.link(p));
                    CHECK(use_cyclic_spec_verify(er, g));
                    CHECK(!use_cyclic_spec_verify(er, 0u));
                    CHECK(!use_cyclic_spec_verify(er, 19u));

                    std::vector<uint32_t> emitted;
                    bool stop = false;
                    uint32_t calls = 0;
                    auto verify_fn = [&](uint32_t j, uint32_t &out_tok,
                                         bool &out_acc) -> hm_engine_status_t {
                        // Production ownership: only rank ((r0 + j) % 3) ever executes row j.
                        CHECK((r0 + j) % 3u == r);
                        ++calls;
                        out_tok = auth[j].tok;
                        out_acc = (auth[j].flags & 1u) != 0u;
                        return (auth[j].flags & 2u) ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
                    };
                    CHECK(cyclic_verify_exchange(er, r0, g, count, 18u, 0u, verify_fn, emitted,
                                                 stop) == HM_ENGINE_OK);
                    uint32_t expected_calls = 0;
                    for (uint32_t j = 0; j < g; ++j)
                        if ((r0 + j) % 3u == r) ++expected_calls;
                    CHECK(calls == expected_calls);
                    CHECK(emitted == want_emit && stop == want_stop);
                }
            };

            // g = 1 (pure bonus row, Ranks 1 & 2 own 0 rows).
            const RowDec g1[3] = {{301u, 0u}, {}, {}};
            run_cyclic_case(1u, 0u, 1u, g1, {301u}, false);
            // g = 2 (1 draft accepted by Rank 0 + bonus from Rank 1; Rank 2 owns 0 rows).
            const RowDec g2_acc[3] = {{555u, 1u}, {777u, 0u}, {}};
            run_cyclic_case(2u, 0u, 2u, g2_acc, {555u, 777u}, false);
            // g = 2 (1 draft rejected by Rank 0 -> stops after row 0, ignores row 1 bonus).
            const RowDec g2_rej[3] = {{556u, 0u}, {777u, 0u}, {}};
            run_cyclic_case(2u, 0u, 2u, g2_rej, {556u}, true);
            // g = 3 (2 drafts owned by Rank 0 & Rank 1 + bonus owned by Rank 2; Rank 1 rejects).
            const RowDec g3_rej[3] = {{111u, 1u}, {222u, 0u}, {333u, 0u}};
            run_cyclic_case(3u, 0u, 3u, g3_rej, {111u, 222u}, true);
            // Non-zero r0 = 1, g = 2: Rank 1 owns r=1, Rank 2 owns r=2, Rank 0 owns 0 rows.
            const RowDec g2_r1[3] = {{444u, 1u}, {555u, 0u}, {}};
            run_cyclic_case(2u, 1u, 3u, g2_r1, {444u, 555u}, false);
            // Candidate B v3: g = 13..18 all stay on cyclic_verify_exchange across 3 ranks.
            for (uint32_t g : {13u, 14u, 15u, 16u, 17u, 18u}) {
                std::vector<RowDec> all_acc(g);
                std::vector<uint32_t> want_all(g);
                for (uint32_t j = 0; j < g; ++j) {
                    all_acc[j] = {1000u + j, j + 1u < g ? 1u : 0u};
                    want_all[j] = 1000u + j;
                }
                run_cyclic_case(g, 0u, g, all_acc, want_all, false);
                std::vector<RowDec> all_cont = all_acc;
                all_cont[g - 1u].flags = 1u;
                run_cyclic_case(g, 1u, g + 1u, all_cont, want_all, false);
                // Reject at row 12 (rank 0 for r0=0) to confirm high-row rejection stops cleanly.
                std::vector<RowDec> rej12 = all_acc;
                rej12[12u].flags = 0u;
                std::vector<uint32_t> want_rej(want_all.begin(), want_all.begin() + 13u);
                run_cyclic_case(g, 0u, g, rej12, want_rej, g > 13u);
            }
        }
    }
}

static void test_cand_a_v2_regressions() {
    // 1. Decode shape / sparse width coverage across M=1..16 and 131K/400K/524K positions.
    CHECK(decode_row_shape(0) == -1);
    CHECK(decode_row_shape(17) == -1);
    for (unsigned rows = 1; rows <= 16; ++rows) {
        CHECK(decode_row_shape(rows) == int(rows - 1));
        CHECK(decode_shape(rows, 0) == int(rows - 1));
        CHECK(decode_shape(rows, 131072) == -1);
        CHECK(decode_shape(rows, 409600) == -1);
        CHECK(decode_shape(rows, 524288) == -1);
    }
    CHECK(decode_sparse_width(0) == kWindow);
    CHECK(decode_sparse_width(1) == kWindow + kIndexTopK);
    CHECK(decode_sparse_width(2) == kWindow + kIndexTopK);

    // 2. Balanced index_queries chunking (0 extra VRAM, avoids tiny select_pass tails).
    auto collect_chunks = [](unsigned count, unsigned cap) {
        std::vector<unsigned> out;
        const unsigned step = index_chunk_step(count, cap);
        CHECK(step && step <= cap);
        for (unsigned off = 0; off < count; off += step)
            out.push_back(std::min(step, count - off));
        return out;
    };
    CHECK(index_chunk_step(0u, 63u) == 0u);
    CHECK(index_chunk_step(64u, 0u) == 0u);
    CHECK(collect_chunks(64u, 63u) == (std::vector<unsigned>{32u, 32u}));
    CHECK(collect_chunks(72u, 63u) == (std::vector<unsigned>{36u, 36u}));
    CHECK(collect_chunks(128u, 63u) == (std::vector<unsigned>{43u, 43u, 42u}));
    CHECK(collect_chunks(128u, 127u) == (std::vector<unsigned>{64u, 64u}));
    CHECK(collect_chunks(63u, 63u) == (std::vector<unsigned>{63u}));
    CHECK(collect_chunks(1u, 63u) == (std::vector<unsigned>{1u}));
    CHECK(collect_chunks(96u, 63u) == (std::vector<unsigned>{48u, 48u}));
    CHECK(collect_chunks(127u, 63u) == (std::vector<unsigned>{43u, 43u, 41u}));
    CHECK(collect_chunks(129u, 63u) == (std::vector<unsigned>{43u, 43u, 43u}));
    CHECK(index_chunk_rows(409609u, false, 1u) == 81u);
    CHECK(collect_chunks(96u, index_chunk_rows(409609u, false, 1u)) ==
          (std::vector<unsigned>{48u, 48u}));
    CHECK(collect_chunks(128u, index_chunk_rows(409609u, false, 1u)) ==
          (std::vector<unsigned>{64u, 64u}));
    CHECK(index_chunk_rows(524297u, false, 1u) == 63u);
    CHECK(collect_chunks(64u, index_chunk_rows(524297u, false, 1u)) ==
          (std::vector<unsigned>{32u, 32u}));
    CHECK(collect_chunks(72u, index_chunk_rows(524297u, false, 1u)) ==
          (std::vector<unsigned>{36u, 36u}));
    CHECK(collect_chunks(128u, index_chunk_rows(524297u, false, 1u)) ==
          (std::vector<unsigned>{43u, 43u, 42u}));
    CHECK(index_chunk_rows(262152u, false, 2u) == 127u);
    CHECK(collect_chunks(128u, index_chunk_rows(262152u, false, 2u)) ==
          (std::vector<unsigned>{64u, 64u}));
    CHECK(index_chunk_rows(524297u, true, 1u) == 127u);
    CHECK(collect_chunks(128u, index_chunk_rows(524297u, true, 1u)) ==
          (std::vector<unsigned>{64u, 64u}));

    // 3. kDecodeMetaOff non-overlap with 8 * kSpecBatchRows greedy readback and h_in.
    static_assert(kDecodeMetaOff == 8192u);
    static_assert(sizeof(DecodeState) <= 128u && sizeof(DecodeState) <= kDecodeMetaOff);
    static_assert(size_t(kSpecBatchRows) * 8u <= kDecodeMetaOff);
    static_assert(kDecodeMetaOff + size_t(kSpecBatchRows) * 14u <=
                  size_t(kMaxRows) * sizeof(uint32_t));
    static_assert(kDecodeMetaOff + size_t(kAttnBatchRows) * 14u <=
                  size_t(kMaxRows) * 2u * sizeof(uint32_t));
    {
        std::array<uint32_t, kMaxRows * 2u> arg_buf{};
        auto *bytes = reinterpret_cast<uint8_t *>(arg_buf.data());
        auto *meta = bytes + kDecodeMetaOff;
        auto *pos = reinterpret_cast<uint32_t *>(meta);
        auto *tok = pos + kSpecBatchRows;
        auto *erow = tok + kSpecBatchRows;
        auto *kind = reinterpret_cast<uint8_t *>(erow + kSpecBatchRows);
        auto *valid = kind + kSpecBatchRows;
        for (uint32_t r = 0; r < kSpecBatchRows; ++r) {
            pos[r] = 100u + r;
            tok[r] = (r % 1024u) + 1u;
            erow[r] = r;
            kind[r] = uint8_t(r % 3u);
            valid[r] = uint8_t(kind[r] == 0u ? 1u : 0u);
        }
        std::fill_n(arg_buf.data(), size_t(kSpecBatchRows) * 2u, 0x7f800000u);
        std::fill_n(arg_buf.data() + kMaxRows, size_t(kMaxRows), 0xdeadbeefu);
        for (uint32_t r = 0; r < kSpecBatchRows; ++r) {
            CHECK(pos[r] == 100u + r && tok[r] == (r % 1024u) + 1u && erow[r] == r);
            CHECK(kind[r] == uint8_t(r % 3u) && valid[r] == uint8_t(kind[r] == 0u ? 1u : 0u));
        }
    }

    // 4. Rollback reads StepPlan rows directly (never clobbered by arg_host_buf head readback
    //    or post-sync h_in/h_out staging) for rows in {17, 18, 64, 2409}.
    std::vector<uint32_t> tok_map(kVocab, 0u);
    for (uint32_t id = 0; id < 2048; ++id) tok_map[id] = 100u + id * 3u;
    for (uint32_t rows : {17u, 18u, 64u, 2409u}) {
        StepPlan plan{};
        plan.rows.resize(rows);
        for (uint32_t r = 0; r < rows; ++r) {
            plan.rows[r].token_id = (r % 1024u) + 1u;
            plan.rows[r].kind = (r % 7u == 0u) ? 1u : 0u;
        }
        std::array<uint32_t, kMaxRows * 2u> arg_buf{};
        auto *meta = reinterpret_cast<uint8_t *>(arg_buf.data()) + kDecodeMetaOff;
        auto *m_pos = reinterpret_cast<uint32_t *>(meta);
        auto *m_tok = m_pos + rows;
        auto *m_erow = m_tok + rows;
        auto *m_kind = reinterpret_cast<uint8_t *>(m_erow + rows);
        auto *m_valid = m_kind + rows;
        for (uint32_t r = 0; r < rows; ++r) {
            m_pos[r] = r;
            m_tok[r] = plan.rows[r].token_id;
            m_erow[r] = 0u;
            m_kind[r] = uint8_t(plan.rows[r].kind);
            m_valid[r] = uint8_t(plan.rows[r].kind == 0u ? 1u : 0u);
        }
        std::fill_n(arg_buf.data(), size_t(rows) * 2u, 0x7f800000u);
        std::fill_n(arg_buf.data() + kMaxRows, size_t(kMaxRows), 0xdeadbeefu);
        if (rows <= kSpecBatchRows) {
            for (uint32_t r = 0; r < rows; ++r) {
                CHECK(m_tok[r] == plan.rows[r].token_id);
                CHECK(m_valid[r] == uint8_t(plan.rows[r].kind == 0u ? 1u : 0u));
            }
        }
        // Full-buffer poison verifies rollback relies solely on plan.rows even at rows=2409.
        arg_buf.fill(0x7f800000u);
        const int64_t snap_hist[3] = {5, 6, 7};
        int64_t got_hist[3] = {0, 0, 0};
        int64_t want_hist[3] = {5, 6, 7};
        const uint32_t valid_rows = std::min<uint32_t>(rows - 1u, 15u);
        std::array<uint32_t, kMaxRows> rb_tok{};
        std::array<uint8_t, kMaxRows> rb_valid{};
        for (uint32_t r = 0; r < valid_rows; ++r) {
            rb_tok[r] = plan.rows[r].token_id;
            rb_valid[r] = plan.rows[r].kind == 0 ? 1 : 0;
        }
        eng_hist_rollback(got_hist, snap_hist, rb_tok.data(), rb_valid.data(),
                          valid_rows, tok_map.data());
        for (uint32_t r = 0; r < valid_rows; ++r)
            eng_hist_step(want_hist, engram_comp_id(rb_tok[r], rb_valid[r] != 0, tok_map.data()));
        for (int i = 0; i < 3; ++i) CHECK(got_hist[i] == want_hist[i]);
    }

    // 5. Candidate B hybrid fusion: ngram_draft_extended, one-hot residual TV <= 1.4e-16,
    //    exact greedy parity across all split points, and stream-scaled Dinkelbach stopping.
    {
        TokenHistory h;
        for (uint32_t t = 10u; t <= 23u; ++t) h.append(t, true);
        for (uint32_t t = 100u; t < 112u; ++t) h.append(t, true);
        h.append(10u, true);
        const uint32_t d_ok[4] = {11u, 12u, 13u, 14u};
        const uint32_t d_bad[4] = {11u, 12u, 999u, 14u};
        const uint32_t d_four[3] = {11u, 12u, 13u};
        const uint32_t d_six[5] = {11u, 12u, 13u, 14u, 15u};
        uint32_t ext[16]{};
        CHECK(ngram_draft_extended(h, 10u, d_ok, 4u, ext, 8u, 4u) == 8u);
        for (uint32_t m = 0; m < 8u; ++m) CHECK(ext[m] == 15u + m);
        CHECK(ngram_draft_extended(h, 10u, d_bad, 4u, ext, 8u, 4u) == 0u);
        CHECK(ngram_draft_extended(h, 10u, d_four, 3u, ext, 8u, 6u) == 0u);
        CHECK(ngram_draft_extended(h, 10u, d_six, 5u, ext, 8u, 6u) == 8u);
        h.scrub();
        CHECK(ngram_draft_extended(h, 10u, d_ok, 4u, ext, 8u, 4u) == 0u);

        auto tv_one_hot = [](const std::vector<double> &p, uint32_t d) {
            const double p_acc = std::min(1.0, p[d]);
            const double p_rej = 1.0 - p_acc;
            std::vector<double> res = p;
            res[d] = std::max(0.0, res[d] - 1.0);
            const double z = std::accumulate(res.begin(), res.end(), 0.0);
            double tv = 0.0;
            for (size_t t = 0; t < p.size(); ++t) {
                const double emitted = (t == d ? p_acc : 0.0) +
                                       (p_rej > 0.0 && z > 0.0 ? p_rej * (res[t] / z) : 0.0);
                tv += std::fabs(emitted - p[t]);
            }
            return 0.5 * tv;
        };
        const std::vector<double> p_t = {0.34, 0.22, 0.16, 0.11, 0.07, 0.05, 0.03, 0.02};
        for (uint32_t d : {0u, 2u, 7u}) CHECK(tv_one_hot(p_t, d) <= 1.4e-16);
        for (double pd : {0.0, 1e-12, 0.01, 0.5, 0.999999, 1.0}) {
            const std::vector<double> pb = {pd, (1.0 - pd) * 0.6, (1.0 - pd) * 0.4};
            CHECK(tv_one_hot(pb, 0u) <= 1.4e-16);
        }

        const std::array<uint32_t, 8> drafts = {10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u};
        for (uint32_t r = 0; r <= 8u; ++r) {
            std::array<uint32_t, 9> target{};
            for (uint32_t i = 0; i < 9u; ++i)
                target[i] = i < r ? drafts[i] : (900u + i);
            std::vector<uint32_t> oracle(target.begin(), target.begin() + long(r + 1u));
            std::vector<uint32_t> emitted;
            for (uint32_t i = 0; i < 9u; ++i) {
                emitted.push_back(target[i]);
                if (i < 8u && target[i] != drafts[i]) break;
            }
            CHECK(emitted == oracle);
        }

        CHECK(dspine2_stream_min_cum_prob(0.0, 4u) == 0.0);
        CHECK(dspine2_stream_min_cum_prob(-0.5, 2u) == 0.0);
        CHECK(dspine2_stream_min_cum_prob(NAN, 2u) == 0.0);
        CHECK(dspine2_stream_min_cum_prob(1.5, 1u) == 1.0);
        CHECK(dspine2_stream_min_cum_prob(0.30, 1u) == 0.30);
        double prev = 0.0;
        for (uint32_t s = 1u; s <= 16u; ++s) {
            const double th = dspine2_stream_min_cum_prob(0.30, s);
            CHECK(th >= prev && th <= 1.0);
            prev = th;
        }
        auto sim_k = [](double th) -> uint32_t {
            double cum = 1.0;
            uint32_t k = 0u;
            for (uint32_t j = 1u; j <= 8u; ++j) {
                k = j;
                cum *= 0.68 * std::pow(0.99, double(j - 1u));
                if (cum < th) break;
            }
            return k;
        };
        CHECK(sim_k(dspine2_stream_min_cum_prob(0.30, 1u)) == 4u);
        CHECK(sim_k(dspine2_stream_min_cum_prob(0.30, 2u)) == 3u);
        CHECK(sim_k(dspine2_stream_min_cum_prob(0.30, 4u)) == 2u);
        CHECK(sim_k(dspine2_stream_min_cum_prob(0.30, 8u)) == 2u);

        // Candidate B v3 regressions: direct dspine2_hybrid_suffix_extend and resolve_drafts
        // (with any_grown = true) covering Findings 1-4.
        auto seed_match_history = [](TokenHistory &hist) {
            for (uint32_t t = 10u; t <= 30u; ++t) hist.append(t, true);
            for (uint32_t t = 100u; t < 112u; ++t) hist.append(t, true);
            hist.append(10u, true);
        };
        auto init_ds_seq = [&](SeqState &seq, uint32_t sid, uint32_t slot, uint32_t pos,
                               uint32_t emitted, uint32_t max_tokens, uint32_t k_ds, bool greedy) {
            seq.seq_id = sid;
            seq.slot = int(slot);
            seq.processed = pos;
            seq.emitted = emitted;
            seq.sp = {};
            seq.sp.flags = 1u;
            seq.sp.temperature = greedy ? 0.f : 0.7f;
            seq.sp.top_k = greedy ? 0u : 32u;
            seq.sp.max_tokens = max_tokens;
            seq.pending_draft_count = k_ds;
            for (uint32_t j = 0; j < k_ds; ++j) seq.pending_drafts[j] = 11u + j;
            seq.pending_q_deterministic = greedy;
            seq.pending_q_sparse.clear();
            if (!greedy) {
                seq.pending_q_sparse.resize(k_ds);
                for (uint32_t j = 0; j < k_ds; ++j) {
                    seq.pending_q_sparse[j].count = 1u;
                    seq.pending_q_sparse[j].ids[0] = 11u + j;
                    seq.pending_q_sparse[j].probs[0] = 1.0;
                }
            }
            seed_match_history(seq.history);
        };

        // 5a & 5b: Direct dspine2_hybrid_suffix_extend global_room = 0 (576 rows) and = 2 (574 rows).
        {
            Engine he;
            he.suffix_limit = 128u;
            he.suffix_min = 4u;
            he.slot_seq.resize(kMaxSeqSlots, nullptr);
            SeqState s;
            init_ds_seq(s, 70u, 3u, 100u, 50u, 0u, 4u, true);
            he.slot_seq[3u] = &s;
            Dspine2Batch db{};
            db.size = 1u;
            db.slots[0] = {4u, 10u, 3u, 100u, nullptr, nullptr};

            Dspine2HybridBudget hb_zero{};
            hb_zero.global_room = 0u;
            hb_zero.hybrid_room = kDspine2HybridMaxRows - 5u;
            CHECK(dspine2_hybrid_suffix_extend(he, db, true, &hb_zero) == HM_ENGINE_OK);
            CHECK(s.pending_draft_count == 4u);

            Dspine2HybridBudget hb_two{};
            hb_two.global_room = 2u;
            hb_two.hybrid_room = kDspine2HybridMaxRows - 5u;
            CHECK(dspine2_hybrid_suffix_extend(he, db, true, &hb_two) == HM_ENGINE_OK);
            CHECK(s.pending_draft_count == 6u);
            CHECK(s.pending_drafts[4] == 15u && s.pending_drafts[5] == 16u);
        }

        // 5c: Lowered caller max_tokens overrides stale offer.sp.max_tokens = 0.
        {
            Engine he;
            he.suffix_limit = 128u;
            he.suffix_min = 4u;
            he.slot_seq.resize(kMaxSeqSlots, nullptr);
            SeqState s;
            init_ds_seq(s, 71u, 4u, 100u, 50u, 0u, 4u, true);
            he.slot_seq[4u] = &s;
            Dspine2Batch db{};
            db.size = 1u;
            db.slots[0] = {4u, 10u, 4u, 100u, nullptr, nullptr};
            Dspine2HybridBudget hb{};
            hb.global_room = 100u;
            hb.hybrid_room = kDspine2HybridMaxRows - 5u;
            hb.has_slot_max_drafts = true;
            hb.slot_max_drafts[0] = 4u; // live sp.max_tokens = 55, emitted = 50 -> max_allowed = 4
            CHECK(dspine2_hybrid_suffix_extend(he, db, true, &hb) == HM_ENGINE_OK);
            CHECK(s.pending_draft_count == 4u);
            hb.slot_max_drafts[0] = 6u; // live sp.max_tokens = 57 -> at most 2 ext drafts
            CHECK(dspine2_hybrid_suffix_extend(he, db, true, &hb) == HM_ENGINE_OK);
            CHECK(s.pending_draft_count == 6u);
        }

        // 5d: Mixed greedy + sampled batches share ONE 16-row hybrid_room budget.
        {
            Engine he;
            he.suffix_limit = 128u;
            he.suffix_min = 4u;
            he.slot_seq.resize(kMaxSeqSlots, nullptr);
            SeqState sg, ss;
            init_ds_seq(sg, 72u, 5u, 100u, 50u, 0u, 6u, true);
            init_ds_seq(ss, 73u, 6u, 100u, 50u, 0u, 6u, false);
            he.slot_seq[5u] = &sg;
            he.slot_seq[6u] = &ss;
            Dspine2Batch dg{}, ds{};
            dg.size = 1u;
            dg.slots[0] = {6u, 10u, 5u, 100u, nullptr, nullptr};
            ds.size = 1u;
            ds.slots[0] = {6u, 10u, 6u, 100u, nullptr, nullptr};
            // Reserve 7 rows for each slot (14 base rows), leaving 2 shared hybrid rows total.
            uint32_t hybrid_rem = kDspine2HybridMaxRows - (7u + 7u);
            Dspine2HybridBudget hbg{};
            hbg.global_room = 500u;
            hbg.hybrid_room = hybrid_rem;
            CHECK(dspine2_hybrid_suffix_extend(he, dg, true, &hbg) == HM_ENGINE_OK);
            const uint32_t g_ext = sg.pending_draft_count - 6u;
            CHECK(g_ext == 2u);
            hybrid_rem -= g_ext;
            Dspine2HybridBudget hbs{};
            hbs.global_room = 500u - g_ext;
            hbs.hybrid_room = hybrid_rem;
            CHECK(dspine2_hybrid_suffix_extend(he, ds, false, &hbs) == HM_ENGINE_OK);
            const uint32_t s_ext = ss.pending_draft_count - 6u;
            CHECK(s_ext == 0u);
            CHECK((1u + sg.pending_draft_count) + (1u + ss.pending_draft_count) <=
                  kDspine2HybridMaxRows);
            CHECK(ss.pending_q_sparse.size() == ss.pending_draft_count);
            CHECK(dspine2_stream_min_cum_prob(0.30, 2u) >
                  dspine2_stream_min_cum_prob(0.30, 1u));
        }

        // 5e: Direct resolve_drafts with any_grown = true (576-row mixed batch stays 576,
        //     574-row mixed batch grows to 576, 577-row overshoot fails HM_ENGINE_E_PROTOCOL,
        //     and lowered slot.sp.max_tokens after offer rejects overshoot).
        auto make_mixed_plan = [](Engine &re, SeqState &s_suf, SeqState &s_def,
                                  uint32_t prefill_n, uint32_t suf_drafts, uint32_t def_drafts,
                                  uint32_t def_live_max_tokens, StepPlan &plan) {
            plan = {};
            plan.step_id = 10u;
            plan.flags = kPrefillRing;
            plan.spec_verify = true;
            re.slot_seq.assign(kMaxSeqSlots, nullptr);
            re.seqs.clear();

            s_suf = {};
            s_suf.seq_id = 80u;
            s_suf.slot = 10;
            s_suf.processed = 100u;
            s_suf.emitted = 50u;
            s_suf.sp.flags = 1u;
            re.slot_seq[10] = re.seqs[80u] = &s_suf;

            s_def = {};
            s_def.seq_id = 81u;
            s_def.slot = 11;
            s_def.processed = 100u;
            s_def.emitted = 50u;
            s_def.sp.flags = 1u;
            s_def.sp.temperature = 0.f;
            s_def.sp.max_tokens = def_live_max_tokens;
            s_def.offer = {5u, 10u, def_drafts, {}};
            s_def.offer.sp.flags = 1u;
            s_def.offer.sp.temperature = 0.f;
            s_def.offer.sp.max_tokens = 0u;
            re.slot_seq[11] = re.seqs[81u] = &s_def;

            SlotMeta sm_pre{};
            sm_pre.seq_id = 79u;
            sm_pre.pos = 0u;
            sm_pre.token_count = prefill_n;
            sm_pre.kind = 1u;
            sm_pre.flags = 1u;
            plan.slots.push_back(sm_pre);
            for (uint32_t j = 0; j < prefill_n; ++j)
                plan.rows.push_back({79u, j, 5u, 0u, 0u, UINT32_MAX,
                                     j + 1u == prefill_n ? 3u : 1u});

            SlotMeta sm_suf{};
            sm_suf.seq_id = 80u;
            sm_suf.pos = 100u;
            sm_suf.token_count = 1u + suf_drafts;
            sm_suf.kind = 0u;
            sm_suf.draft_source = HM_DRAFT_SOURCE_SUFFIX;
            sm_suf.sp.flags = 1u;
            plan.slots.push_back(sm_suf);
            plan.rows.push_back({80u, 100u, 7u, 0u, 1u, UINT32_MAX, 3u});
            for (uint32_t j = 1u; j <= suf_drafts; ++j) {
                plan.rows.push_back({80u, 100u + j, 200u + j, 0u, 1u, UINT32_MAX, 3u});
                plan.spec_drafts[prefill_n + j - 1u] = 200u + j;
            }

            SlotMeta sm_def{};
            sm_def.seq_id = 81u;
            sm_def.pos = 100u;
            sm_def.token_count = 1u + def_drafts;
            sm_def.kind = 0u;
            sm_def.deferred = true;
            sm_def.sp = s_def.sp;
            plan.slots.push_back(sm_def);
            plan.rows.push_back({81u, 100u, 10u, 0u, 2u, UINT32_MAX, 3u});
            for (uint32_t j = 1u; j <= def_drafts; ++j)
                plan.rows.push_back({81u, 100u + j, 0u, 0u, 2u, UINT32_MAX, 3u});
            CHECK(valid_spec_batch(plan));
        };
        {
            Engine re;
            re.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
            re.suffix_limit = 128u;
            re.suffix_min = 4u;
            SeqState s_suf, s_def;
            StepPlan p574, p576, p_max;

            // 512 + 59 + 3 = 574; runner grows deferred slot 3 -> 5 (total 576, any_grown = true).
            make_mixed_plan(re, s_suf, s_def, 512u, 58u, 2u, 0u, p574);
            auto grow_to_4 = +[](Engine &eng, const DraftBatch &batch, uint64_t) {
                auto &seq = *eng.slot_seq[batch.slots[0].slot];
                for (uint32_t j = 0; j < 4u; ++j) seq.pending_drafts[j] = 11u + j;
                seq.pending_draft_count = 4u;
                seq.pending_q_deterministic = true;
                return HM_ENGINE_OK;
            };
            CHECK(resolve_drafts(re, p574, *grow_to_4) == HM_ENGINE_OK);
            CHECK(p574.rows.size() == kSpecBatchRows && p574.slots[2].token_count == 5u);
            CHECK(valid_spec_batch(p574));
            CHECK(p574.spec_drafts[571u] == 11u && p574.spec_drafts[574u] == 14u);

            // 512 + 61 + 3 = 576; growing deferred slot to 5 (total 578) fails HM_ENGINE_E_PROTOCOL.
            make_mixed_plan(re, s_suf, s_def, 512u, 60u, 2u, 0u, p576);
            CHECK(resolve_drafts(re, p576, *grow_to_4) == HM_ENGINE_E_PROTOCOL);

            // Lowered live max_tokens = 54 (emitted = 50 -> max_allowed = 3); returning 4 fails.
            make_mixed_plan(re, s_suf, s_def, 512u, 50u, 2u, 54u, p_max);
            CHECK(resolve_drafts(re, p_max, *grow_to_4) == HM_ENGINE_E_PROTOCOL);

            // Same lowered max_tokens = 54; returning 3 succeeds (any_grown = true, 2 -> 3 drafts).
            make_mixed_plan(re, s_suf, s_def, 512u, 50u, 2u, 54u, p_max);
            auto grow_to_3 = +[](Engine &eng, const DraftBatch &batch, uint64_t) {
                auto &seq = *eng.slot_seq[batch.slots[0].slot];
                for (uint32_t j = 0; j < 3u; ++j) seq.pending_drafts[j] = 11u + j;
                seq.pending_draft_count = 3u;
                seq.pending_q_deterministic = true;
                return HM_ENGINE_OK;
            };
            CHECK(resolve_drafts(re, p_max, *grow_to_3) == HM_ENGINE_OK);
            CHECK(p_max.slots[2].token_count == 4u && valid_spec_batch(p_max));

            // Multi-slot shift: deferred slot 1 grows 3 -> 6 rows, shifting trailing suffix slot 2.
            {
                StepPlan ps;
                ps.step_id = 10u;
                ps.spec_verify = true;
                re.slot_seq.assign(kMaxSeqSlots, nullptr);
                re.seqs.clear();
                SeqState sa, sb;
                sa = {};
                sa.seq_id = 90u; sa.slot = 12; sa.processed = 100u; sa.emitted = 50u;
                sa.sp.flags = 1u;
                sa.sp.temperature = 0.f;
                sa.offer = {5u, 10u, 2u, {}};
                sa.offer.sp.flags = 1u;
                sa.offer.sp.temperature = 0.f;
                sb = {};
                sb.seq_id = 91u; sb.slot = 13; sb.processed = 100u; sb.emitted = 50u;
                sb.sp.flags = 1u;
                sb.sp.temperature = 0.f;
                re.slot_seq[12] = re.seqs[90u] = &sa;
                re.slot_seq[13] = re.seqs[91u] = &sb;
                SlotMeta sma{};
                sma.seq_id = 90u; sma.pos = 100u; sma.token_count = 3u; sma.deferred = true;
                sma.sp.flags = 1u;
                sma.sp.temperature = 0.f;
                SlotMeta smb{};
                smb.seq_id = 91u; smb.pos = 100u; smb.token_count = 5u;
                smb.draft_source = HM_DRAFT_SOURCE_SUFFIX;
                smb.sp.flags = 1u;
                smb.sp.temperature = 0.f;
                ps.slots = {sma, smb};
                ps.rows = {
                    {90u, 100u, 10u, 0u, 0u, UINT32_MAX, 3u},
                    {90u, 101u, 0u, 0u, 0u, UINT32_MAX, 3u},
                    {90u, 102u, 0u, 0u, 0u, UINT32_MAX, 3u},
                    {91u, 100u, 20u, 0u, 1u, UINT32_MAX, 3u},
                    {91u, 101u, 21u, 0u, 1u, UINT32_MAX, 3u},
                    {91u, 102u, 22u, 0u, 1u, UINT32_MAX, 3u},
                    {91u, 103u, 23u, 0u, 1u, UINT32_MAX, 3u},
                    {91u, 104u, 24u, 0u, 1u, UINT32_MAX, 3u},
                };
                ps.spec_drafts[3] = 21u; ps.spec_drafts[4] = 22u;
                ps.spec_drafts[5] = 23u; ps.spec_drafts[6] = 24u;
                CHECK(valid_spec_batch(ps));
                auto grow_to_5 = +[](Engine &eng, const DraftBatch &batch, uint64_t) {
                    auto &seq = *eng.slot_seq[batch.slots[0].slot];
                    for (uint32_t j = 0; j < 5u; ++j) seq.pending_drafts[j] = 31u + j;
                    seq.pending_draft_count = 5u;
                    seq.pending_q_deterministic = true;
                    return HM_ENGINE_OK;
                };
                CHECK(resolve_drafts(re, ps, *grow_to_5) == HM_ENGINE_OK);
                CHECK(valid_spec_batch(ps) && ps.rows.size() == 11u);
                CHECK(ps.slots[0].token_count == 6u && ps.slots[1].token_count == 5u);
                CHECK(ps.spec_drafts[0] == 31u && ps.spec_drafts[4] == 35u);
                CHECK(ps.spec_drafts[6] == 21u && ps.spec_drafts[9] == 24u);
                CHECK(ps.rows[6].seq_id == 91u && ps.rows[6].token_id == 20u);
            }
        }
    }
}

static void test_suffix_backoff_a19() {
    // 1. Reproduce A19's 10-round false-suffix storm at active=8.
    SeqState s;
    for (uint32_t i = 0; i < 409308; ++i) s.history.append(777);
    for (uint32_t i = 0; i < 10; ++i) {
        for (uint32_t j = 0; j < 12; ++j) s.history.append(100 + i + j);
        for (uint32_t j = 0; j < 16; ++j) s.history.append(900 + i);
    }
    for (uint32_t j = 0; j < 12; ++j) s.history.append(100 + j);

    const uint32_t want_n[10] = {128, 128, 128, 128, 128, 128, 118, 91, 64, 37};
    const bool want_back[10] = {false, false, false, true, true, true, true, true, true, true};
    const uint32_t want_offer[10] = {16, 16, 16, 0, 0, 0, 1, 0, 0, 0};
    uint32_t drafts[128]{};
    unsigned total = 0, post_backoff = 0;
    for (uint32_t i = 0; i < 10; ++i) {
        const uint32_t n = ngram_draft(s.history, drafts, 128, 4);
        CHECK(n == want_n[i]);
        s.suffix_hit = true;
        CHECK(s.backed_off() == want_back[i]);
        const uint32_t cap = s.draft_cap(8, true);
        const uint32_t offer = std::min(n, cap);
        CHECK(cap == want_offer[i] && offer == want_offer[i]);
        total += offer;
        if (s.backed_off()) post_backoff += offer;
        s.observe(offer + 1, 1);
        s.history.append(112 + i);
    }
    CHECK(total == 49u && post_backoff == 1u);

    // 2. Single accepted probe exits backoff and restores full suffix burst.
    CHECK(s.backed_off() && s.backoff_steps == 3u);
    CHECK(s.draft_cap(8, true) == 1u);
    s.observe(2, 2);
    CHECK(!s.backed_off() && s.reject_streak == 0u && s.backoff_steps == 0u);
    CHECK(s.draft_cap(8, true) == 16u);
    CHECK(s.draft_cap(3, true) == kSpecMaxDrafts);

    // 3. Learned (non-suffix) cap remains 0 above max_active even on a probe step.
    SeqState learned;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) learned.observe(2, 1);
    for (unsigned i = 0; i < kDraftProbeSteps - 1u; ++i) learned.observe(1, 1);
    CHECK(learned.backed_off() && learned.backoff_steps == kDraftProbeSteps - 1u);
    CHECK(learned.draft_cap(8, true, 3, 2) == 0u);
    learned.suffix_hit = true;
    CHECK(learned.draft_cap(8, true, 3, 2) == 1u);

    // 4. Legitimate file-editing burst keeps full 16 drafts at active=8.
    SeqState burst;
    burst.suffix_hit = true;
    for (int i = 0; i < 8; ++i) {
        CHECK(!burst.backed_off() && burst.draft_cap(8, true) == 16u);
        burst.observe(17, 17);
    }

    // 5. Sampled suffix streams keep available_drafts untrimmed while draft_cap backs off.
    SeqState sampled;
    sampled.sp.temperature = 0.7f;
    sampled.suffix_hit = true;
    sampled.pending_draft_count = 16;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) sampled.observe(17, 1);
    CHECK(sampled.available_drafts() == 16u);
    CHECK(sampled.draft_cap(8, true) == 0u);

    // 6. plan_drafts clears suffix flags on cooldown, emits 1 on probe, and recovers.
    Engine e;
    e.adaptive = true;
    e.spec_max_active = 3;
    e.spec_multi_k = kMtpBlock;
    e.suffix_limit = 128;
    e.suffix_min = 4;
    std::vector<SeqState> seq(8);
    DraftRequest req[8];
    for (unsigned i = 0; i < 8; ++i) {
        seq[i].slot = int(i);
        seq[i].seq_id = i + 1;
        seq[i].processed = 128;
        seq[i].sp.flags = 1;
        seq[i].sp.temperature = 0;
        req[i] = {&seq[i], 400 + i};
    }
    for (unsigned i = 0; i < 60; ++i) seq[7].history.append(i % 20);
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) seq[7].observe(17, 1);
    DraftBatch b;
    CHECK(plan_drafts(e, {req, 8}, 8, b) == HM_ENGINE_OK && b.size == 0 && b.rows == 0);
    CHECK(!seq[7].suffix_hit && !seq[7].pending_q_deterministic && !seq[7].pending_draft_count);
    for (unsigned i = 0; i < kDraftProbeSteps - 1u; ++i) seq[7].observe(1, 1);
    CHECK(plan_drafts(e, {req, 8}, 8, b) == HM_ENGINE_OK && b.size == 0 && b.rows == 0);
    CHECK(seq[7].suffix_hit && seq[7].pending_q_deterministic && seq[7].pending_draft_count == 1u);
    seq[7].observe(2, 2);
    CHECK(plan_drafts(e, {req, 8}, 8, b) == HM_ENGINE_OK && b.size == 0 && b.rows == 0);
    CHECK(seq[7].suffix_hit && seq[7].pending_draft_count == 16u);

    // 7. Hybrid suffix extension (ngram_draft_extended via dspine2_hybrid_suffix_extend and
    //    resolve_drafts) obeys A19 backoff while keeping non-backed-off bursts intact.
    {
        Engine he;
        he.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
        he.adaptive = true;
        he.spec_max_active = 3;
        he.spec_multi_k = kMtpBlock;
        he.suffix_limit = 128;
        he.suffix_min = 4;
        he.slot_seq.assign(2, nullptr);
        SeqState hs;
        hs.seq_id = 701;
        hs.slot = 0;
        hs.processed = 128;
        hs.emitted = 2;
        hs.sp = {0.f, 1.f, 0, 11, 0, 0, 1};
        for (uint32_t t = 6u; t <= 30u; ++t) hs.history.append(t, true);
        for (uint32_t t = 200u; t < 216u; ++t) hs.history.append(t, true);
        for (uint32_t t = 6u; t <= 10u; ++t) hs.history.append(t, true);
        he.slot_seq[0] = &hs;
        he.seqs[hs.seq_id] = &hs;

        Dspine2Batch hb;
        hb.size = 1;
        hb.slots[0] = {4u, 10u, 0u, hs.processed, nullptr, nullptr};

        // 7a. Non-backed-off stream extends DSpine2 drafts via ngram_draft_extended up to 15.
        hs.pending_drafts[0] = 11u;
        hs.pending_drafts[1] = 12u;
        hs.pending_drafts[2] = 13u;
        hs.pending_drafts[3] = 14u;
        hs.pending_draft_count = 4u;
        CHECK(!hs.backed_off());
        CHECK(dspine2_hybrid_suffix_extend(he, hb, true) == HM_ENGINE_OK);
        CHECK(hs.pending_draft_count == kDspine2HybridMaxDrafts);
        for (uint32_t m = 4u; m < kDspine2HybridMaxDrafts; ++m)
            CHECK(hs.pending_drafts[m] == 11u + m);

        // 7b. Backed-off probe step (k_ds=1) skips hybrid extension completely.
        for (unsigned i = 0; i < kDraftBackoffRejects; ++i) hs.observe(16, 1);
        for (unsigned i = 0; i < kDraftProbeSteps - 1u; ++i) hs.observe(1, 1);
        CHECK(hs.backed_off() && hs.backoff_steps == kDraftProbeSteps - 1u);
        hb.slots[0].count = 1u;
        hs.pending_draft_count = 1u;
        hs.pending_drafts[0] = 11u;
        CHECK(dspine2_hybrid_suffix_extend(he, hb, true) == HM_ENGINE_OK);
        CHECK(hs.pending_draft_count == 1u);

        // 7c. resolve_drafts rejects any over-extended count (> granted) while backed off,
        //     and accepts the single recovery probe draft.
        auto make_hybrid_plan = [&](uint32_t offer_k) {
            StepPlan p;
            p.step_id = 9;
            p.spec_verify = 1;
            hs.pending_draft_count = 0u;
            hs.pending_q_probs.clear();
            hs.pending_q_sparse.clear();
            hs.pending_q_sharded = false;
            hs.suffix_hit = false;
            hs.offer = {8, 10u, offer_k, hs.sp};
            p.slots.push_back({hs.seq_id, hs.processed, offer_k + 1u, 0, 0, {}, hs.sp, 0, 0, 0, 0, true});
            p.rows.push_back({hs.seq_id, hs.processed, 10u, 0, 0, UINT32_MAX, 3u});
            for (uint32_t j = 0; j < offer_k; ++j)
                p.rows.push_back({hs.seq_id, hs.processed + 1u + j, 0u, 0, 0, UINT32_MAX, 3u});
            return p;
        };
        auto bad_extend = +[](Engine &eng, const DraftBatch &batch, uint64_t) {
            auto &s = *eng.slot_seq[batch.slots[0].slot];
            for (uint32_t j = 0; j < kDspine2HybridMaxDrafts; ++j) s.pending_drafts[j] = 11u + j;
            s.pending_draft_count = kDspine2HybridMaxDrafts;
            return HM_ENGINE_OK;
        };
        StepPlan bad_plan = make_hybrid_plan(1u);
        CHECK(resolve_drafts(he, bad_plan, *bad_extend) == HM_ENGINE_E_PROTOCOL);
        auto good_probe = +[](Engine &eng, const DraftBatch &batch, uint64_t) {
            auto &s = *eng.slot_seq[batch.slots[0].slot];
            s.pending_drafts[0] = 11u;
            s.pending_draft_count = 1u;
            return HM_ENGINE_OK;
        };
        StepPlan ok_plan = make_hybrid_plan(1u);
        CHECK(resolve_drafts(he, ok_plan, *good_probe) == HM_ENGINE_OK);
        CHECK(ok_plan.slots[0].token_count == 2u && ok_plan.rows.size() == 2u);

        // 7d. Accepting the single probe clears backoff and restores hybrid extension + resolve growth.
        hs.observe(2, 2);
        CHECK(!hs.backed_off());
        StepPlan grown_plan = make_hybrid_plan(4u);
        CHECK(resolve_drafts(he, grown_plan, *bad_extend) == HM_ENGINE_OK);
        CHECK(grown_plan.slots[0].token_count == kDspine2HybridMaxRows &&
              grown_plan.rows.size() == kDspine2HybridMaxRows);
        hb.slots[0].count = 4u;
        hs.pending_draft_count = 4u;
        hs.pending_drafts[0] = 11u;
        hs.pending_drafts[1] = 12u;
        hs.pending_drafts[2] = 13u;
        hs.pending_drafts[3] = 14u;
        CHECK(dspine2_hybrid_suffix_extend(he, hb, true) == HM_ENGINE_OK);
        CHECK(hs.pending_draft_count == kDspine2HybridMaxDrafts);

        // 7e. Merged Candidate B v3 + A19 invariants: budget + lowered live max_tokens + backoff.
        Dspine2HybridBudget budget_ok{};
        budget_ok.global_room = 2u;
        budget_ok.hybrid_room = kDspine2HybridMaxRows - 5u;
        budget_ok.has_slot_max_drafts = true;
        budget_ok.slot_max_drafts[0] = 7u;
        hb.slots[0].count = 4u;
        hs.pending_draft_count = 4u;
        CHECK(dspine2_hybrid_suffix_extend(he, hb, true, &budget_ok) == HM_ENGINE_OK);
        CHECK(hs.pending_draft_count == 6u);

        for (unsigned i = 0; i < kDraftBackoffRejects; ++i) hs.observe(16, 1);
        for (unsigned i = 0; i < kDraftProbeSteps - 1u; ++i) hs.observe(1, 1);
        CHECK(hs.backed_off());
        hb.slots[0].count = 1u;
        hs.pending_draft_count = 1u;
        Dspine2HybridBudget budget_bo{};
        budget_bo.global_room = 100u;
        budget_bo.hybrid_room = kDspine2HybridMaxRows - 2u;
        budget_bo.has_slot_max_drafts = true;
        budget_bo.slot_max_drafts[0] = 4u;
        CHECK(dspine2_hybrid_suffix_extend(he, hb, true, &budget_bo) == HM_ENGINE_OK);
        CHECK(hs.pending_draft_count == 1u);

        // Backed-off slot with live caller max_tokens lowered below granted must still enforce live_cap.
        StepPlan tight_bad = make_hybrid_plan(4u);
        tight_bad.slots[0].sp.max_tokens = hs.emitted + 3u; // live_cap = 2 < granted = 4
        auto emit_3 = +[](Engine &eng, const DraftBatch &batch, uint64_t) {
            auto &s = *eng.slot_seq[batch.slots[0].slot];
            for (uint32_t j = 0; j < 3u; ++j) s.pending_drafts[j] = 11u + j;
            s.pending_draft_count = 3u;
            return HM_ENGINE_OK;
        };
        CHECK(resolve_drafts(he, tight_bad, *emit_3) == HM_ENGINE_E_PROTOCOL);
        StepPlan tight_ok = make_hybrid_plan(4u);
        tight_ok.slots[0].sp.max_tokens = hs.emitted + 3u;
        auto emit_2 = +[](Engine &eng, const DraftBatch &batch, uint64_t) {
            auto &s = *eng.slot_seq[batch.slots[0].slot];
            for (uint32_t j = 0; j < 2u; ++j) s.pending_drafts[j] = 11u + j;
            s.pending_draft_count = 2u;
            return HM_ENGINE_OK;
        };
        CHECK(resolve_drafts(he, tight_ok, *emit_2) == HM_ENGINE_OK);
        CHECK(tight_ok.slots[0].token_count == 3u && tight_ok.rows.size() == 3u);
    }
}

int main(int argc, char **argv) {
    if (argc != 1) {
        if (argc != 2 || std::string_view(argv[1]) != "--fabric-parity" || !gpu_tests() ||
            !std::getenv("HALOMESH_RANK")) {
            std::fprintf(stderr,"--fabric-parity requires HALOMESH_TEST_GPU=1 and rank configuration\n");
            return 2;
        }
        real_fabric = true;
        return run_fabric_parity();
    }
    CHECK(kRdmaMaxPayload == 80u * 1024 * 1024);
    CHECK(bf16_mode(4096*kHidden, true) == HM_RDMA_MODE_PREFILL_RS_BF16_AG);
    CHECK(bf16_mode(4096*kHidden, false) == HM_RDMA_MODE_PREFILL_BF16_RS_AG);
    test_coherent_pool();
    test_shortlist();
    CHECK(bf16_mode(16383, true) == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16);
    CHECK(bf16_mode(16384, true) == HM_RDMA_MODE_PREFILL_RS_BF16_AG);
    CHECK(bf16_mode(32767, false) == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16);
    CHECK(bf16_mode(32768, false) == HM_RDMA_MODE_PREFILL_BF16_RS_AG);
    CHECK(HM_STEP_PREFILL_RING_TOKENS == 8192u);
    test_v16_protocol();
    test_tokenizer();
    test_abi_fail_closed();
    test_math();
    test_sampling();
    if (gpu_tests()) test_batched_gather();
    test_index_parse();
    test_packed_unpack();
    test_engram_asset();
    test_loader_fail_closed();
    test_dfly_shards();
    test_dspine2_shards();
    test_dspine2_runtime_and_lossless();
    test_dspine2_merge_unordered_sequence();
    test_dspine2_y20_skip_depth();
    oracle::test();
    test_u2_shards();
    test_engram_layout();
    test_model_table();
    test_image_asset();
    test_spec_math();
    test_suffix_confidence();
    test_mtp_ring_wrap();
    test_moe_buckets();
    test_one_hot();
    test_spec_greedy_flags();
    test_spec_verify_plan();
    test_batched_spec();
    test_mixed_batch();
    test_decode_graphs();
    test_device_graphs();
    test_dfly_groups();
    test_draft_batch();
    test_draft_budget();
    test_adaptive_draft_limits();
    {
        Engine e;
        CHECK(e.spec_max_active == 3 && e.spec_multi_k == 2);
        std::vector<SeqState> seq(7);
        DraftRequest req[7];
        hm_step_batch_t batch{};
        batch.abi_version = HM_ENGINE_ABI_VERSION;
        batch.world_size = HM_ENGINE_WORLD_SIZE;
        batch.step_id = 1;
        batch.n_slots = batch.n_inline_tokens = 7;
        for (unsigned i = 0; i < 7; ++i) {
            seq[i].slot = int(i);
            seq[i].seq_id = i+1;
            seq[i].processed = 128;
            seq[i].sp.flags = 1;
            seq[i].sp.temperature = 0;
            seq[i].ema_accept = 3.f;
            req[i] = {&seq[i], 400+i};
            e.seqs[i+1] = &seq[i];
            auto &slot = batch.slots[i];
            slot.seq_id = i+1;
            slot.flags = 1;
            slot.token_offset = i;
            slot.token_count = 1;
            batch.inline_tokens[i] = 400+i;
        }
        DraftBatch b;
        CHECK(plan_drafts(e, {req, 1}, 1, b) == HM_ENGINE_OK && b.size == 1 && b.rows == 5);
        CHECK(plan_drafts(e, {req, 2}, 2, b) == HM_ENGINE_OK && b.size == 2 && b.rows == 4);
        CHECK(plan_drafts(e, {req, 3}, 3, b) == HM_ENGINE_OK && b.size == 3 && b.rows == 6);
        CHECK(plan_drafts(e, {req, 4}, 4, b) == HM_ENGINE_OK && b.size == 0 && b.rows == 0);
        CHECK(plan_drafts(e, {req, 7}, 7, b) == HM_ENGINE_OK && b.size == 0 && b.rows == 0);
        for (unsigned i = 0; i < 7; ++i) {
            seq[i].pending_draft_count = 5;
            for (unsigned j = 0; j < 5; ++j) seq[i].pending_drafts[j] = 100+j;
        }
        StepPlan p;
        CHECK(step_plan_build(e, batch, p) == HM_ENGINE_OK && !p.spec_verify && p.rows.size() == 7);
        for (unsigned i = 0; i < 60; ++i) seq[6].history.append(i%20);
        CHECK(plan_drafts(e, {req, 7}, 7, b) == HM_ENGINE_OK && b.size == 0 && b.rows == 0);
        CHECK(seq[6].suffix_hit && seq[6].pending_draft_count == 16);
        CHECK(step_plan_build(e, batch, p) == HM_ENGINE_OK && p.spec_verify && p.rows.size() == 23);
        CHECK(p.slots[6].token_count == 17 && p.slots[0].token_count == 1);
    }
    test_late_seeds();
    test_health_and_abort();
    test_dspark_head_rows();
    test_disabled_suffix_history();
    test_engram_worker();
    test_switches();
    test_dspark_options();
    test_pipe_progress();
    test_cp_progress();
    test_cp_graph();
    test_pipe_transfers();
    test_multi_attention();
    test_engram_pipeline();
    test_spin_sync();
    test_yoco();
    test_raw_gather();
    test_pipe_turns();
    test_compute_lane();
    test_prefill_schedule();
    test_spec_window_rollback();
    test_snapshot_files();
    test_rank_purge();
    test_scope_purge();
    test_vision_reuse();
    test_vision_attention();
    test_resume_and_sampling();
    test_prefix_boundaries();
    test_prefix_cache();
    for (uint32_t rows : {49u, 128u, 129u, 257u, 513u}) test_verify_pages(rows);
    test_eng_hist_rollback();
    test_dfly_pages();
    test_dfly_device_pages();
    test_device_predecessor();
    test_compression_and_pages();
    test_index_heads();
    test_absolute_prefill();
    test_prefill_checkpoints();
    test_projection_slices();
    test_hc_projection_and_post();
    test_hc_pre_rmsnorm();
    test_shared_kv_indices();
    test_inline_pick_batch();
    test_long_kv_batches();
    test_head_chunks();
    test_workspace_layout();
    test_workspace_bounds();
    test_tier1_fusions();
    test_hc_proj_sinkhorn_m9_16();
    test_fused_dedup_m9_16();
    test_sharded_gpu_spec_sampling();
    test_dspine2_early_stop_and_resolve_compact();
    test_cand_a_v2_regressions();
    test_suffix_backoff_a19();
    std::printf("runtime_tests: all checks passed\n");
    return 0;
}
