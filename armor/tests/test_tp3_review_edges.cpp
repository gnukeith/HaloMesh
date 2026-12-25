#include "../src/kernels.hpp"
#include "../src/tp3_consent.hpp"
#include "../src/tp3_model.hpp"
#include "../src/tp3_transport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

using namespace hm::tp3;
using Clock = std::chrono::steady_clock;

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void fill_bf16(std::vector<uint16_t> &v, uint64_t seed, float scale) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t h = splitmix64(seed ^ (i * 0x9e3779b185ebca87ULL));
        const float u = float(int64_t(h & 0xffffu) - 32768) / 32768.0f;
        v[i] = hm::kernels::f32_to_bf16(u * scale);
    }
}

static void fill_norm(std::vector<uint16_t> &v, uint64_t seed) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t h = splitmix64(seed ^ (i * 0xbf58476d1ce4e5b9ULL));
        v[i] = hm::kernels::f32_to_bf16(0.75f + 0.5f * float(h & 0xffffu) / 65535.0f);
    }
}

static RawLayerWeights make_layer(const hm::d1::Config &cfg, hm::d1::LayerType type,
                                  uint64_t seed) {
    const int H = cfg.hidden, I = cfg.intermediate, HD = cfg.head_dim, NH = cfg.heads,
              NKV = cfg.kv_heads, KV = NKV * HD, L = cfg.conv_l_cache;
    RawLayerWeights lw;
    lw.type = type;
    lw.op_norm.resize(size_t(H));
    lw.post_op_norm.resize(size_t(H));
    lw.ffn_norm.resize(size_t(H));
    lw.post_ffn_norm.resize(size_t(H));
    fill_norm(lw.op_norm, seed + 1);
    fill_norm(lw.post_op_norm, seed + 2);
    fill_norm(lw.ffn_norm, seed + 3);
    fill_norm(lw.post_ffn_norm, seed + 4);
    const float wscale = 1.0f / std::sqrt(float(H));
    lw.w1.resize(size_t(I) * size_t(H));
    lw.w3.resize(size_t(I) * size_t(H));
    lw.w2.resize(size_t(H) * size_t(I));
    fill_bf16(lw.w1, seed + 10, wscale);
    fill_bf16(lw.w3, seed + 11, wscale);
    fill_bf16(lw.w2, seed + 12, 1.0f / std::sqrt(float(I)));
    if (type == hm::d1::LayerType::Conv) {
        lw.conv_in.resize(size_t(3 * H) * size_t(H));
        lw.conv_out.resize(size_t(H) * size_t(H));
        lw.conv_w.resize(size_t(H) * size_t(L));
        fill_bf16(lw.conv_in, seed + 20, wscale);
        fill_bf16(lw.conv_out, seed + 21, wscale);
        fill_bf16(lw.conv_w, seed + 22, 0.25f);
    } else {
        lw.q_proj.resize(size_t(H) * size_t(H));
        lw.k_proj.resize(size_t(KV) * size_t(H));
        lw.v_proj.resize(size_t(KV) * size_t(H));
        lw.o_proj.resize(size_t(H) * size_t(H));
        lw.gate_proj.resize(size_t(NH) * size_t(H));
        lw.q_norm.resize(size_t(HD));
        lw.k_norm.resize(size_t(HD));
        fill_bf16(lw.q_proj, seed + 30, wscale);
        fill_bf16(lw.k_proj, seed + 31, wscale);
        fill_bf16(lw.v_proj, seed + 32, wscale);
        fill_bf16(lw.o_proj, seed + 33, wscale);
        fill_bf16(lw.gate_proj, seed + 34, wscale);
        fill_norm(lw.q_norm, seed + 35);
        fill_norm(lw.k_norm, seed + 36);
    }
    return lw;
}

static hm::d1::Config mini_cfg() {
    hm::d1::Config c = make_d1_2b_config();
    c.hidden = 64;
    c.intermediate = 240;
    c.vocab = 256;
    c.heads = 16;
    c.kv_heads = 4;
    c.head_dim = 4;
    c.sliding_window = 8;
    return c;
}

static RawModelWeights mini_weights(const hm::d1::Config &cfg, uint64_t seed) {
    RawModelWeights rw;
    rw.embed.resize(size_t(cfg.vocab) * size_t(cfg.hidden));
    rw.embed_norm.resize(size_t(cfg.hidden));
    fill_bf16(rw.embed, seed + 100, 0.5f);
    fill_norm(rw.embed_norm, seed + 101);
    for (int li = 0; li < cfg.layers; ++li)
        rw.banks.push_back(make_layer(cfg, cfg.layer_types[size_t(li)],
                                      seed + uint64_t(li + 1) * 1000u));
    return rw;
}

static bool bit_equal(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static void run_single(Tp3Model models[3], LocalCpuTp3Transport &fabric,
                       const std::vector<int> &ids, int state_len, const std::vector<int> &question,
                       const std::vector<size_t> &answer_slots, const std::vector<int> &option_ids,
                       int warm_cached_rows, Tp3Status st[3], std::vector<float> out[3],
                       std::string errs[3]) {
    std::thread th[3];
    for (int r = 0; r < 3; ++r) {
        th[r] = std::thread([&, r] {
            st[r] = models[r].forward_logits(ids, state_len, question, answer_slots, option_ids,
                                             Clock::now() + std::chrono::seconds(5), &fabric,
                                             out[r], errs[r], warm_cached_rows);
        });
    }
    for (auto &t : th) t.join();
}

static void test_small_warm_prefix_and_multibatch_burst() {
    const hm::d1::Config cfg = mini_cfg();
    const RawModelWeights raw = mini_weights(cfg, 0xC0FFEEULL);
    SingleNodeReferenceModel ref;
    std::string err;
    CHECK(ref.load_from_memory(cfg, raw, 32, err) == Tp3Status::Ok);

    Tp3Model models[3];
    for (uint32_t r = 0; r < 3; ++r) {
        Tp3Config tc;
        tc.rank = r;
        tc.threads = 1;
        tc.max_tokens = 32;
        tc.prefix_rows = 3;
        tc.transport_kind = Tp3TransportKind::LocalCpuFabric;
        tc.shard_vocab = true;
        CHECK(models[r].load_from_memory(cfg, raw, tc, err) == Tp3Status::Ok);
    }

    // Small warm prefix (prefix = 3 < conv history=6), with one live token changed.
    std::vector<int> ids(20);
    for (int i = 0; i < 20; ++i) ids[size_t(i)] = (i * 11 + 5) % cfg.vocab;
    const int state_len = 14;
    std::vector<int> question(20, -1);
    for (int i = 14; i < 20; ++i) question[size_t(i)] = 1 + ((i - 14) % 3);
    const std::vector<size_t> answer_slots = {19, 16};
    const std::vector<int> options = {2, 7, 13, 21};
    std::vector<float> expected;
    CHECK(ref.forward_logits(ids, state_len, question, answer_slots, options, expected, err) ==
          Tp3Status::Ok);
    LocalCpuTp3Transport fabric(128);
    Tp3Status st[3]{};
    std::vector<float> out[3];
    std::string errs[3];
    run_single(models, fabric, ids, state_len, question, answer_slots, options, 0, st, out, errs);
    for (int r = 0; r < 3; ++r) CHECK(st[r] == Tp3Status::Ok && bit_equal(out[r], expected));

    fabric.reset();
    std::vector<int> ids2 = ids;
    ids2[3] ^= 1;  // First live row; cached prefix rows 0..2 stay valid.
    expected.clear();
    CHECK(ref.forward_logits(ids2, state_len, question, answer_slots, options, expected, err) ==
          Tp3Status::Ok);
    run_single(models, fabric, ids2, state_len, question, answer_slots, options, 3, st, out, errs);
    for (int r = 0; r < 3; ++r) CHECK(st[r] == Tp3Status::Ok && bit_equal(out[r], expected));

    // Multi-batch burst with different owner lengths and sharded vocabulary.
    fabric.reset();
    std::vector<Tp3OwnerRequest> owners(5);
    const int lengths[5] = {5, 9, 14, 20, 7};
    for (int u = 0; u < 5; ++u) {
        auto &o = owners[size_t(u)];
        const int T = lengths[u];
        o.ids.resize(size_t(T));
        for (int i = 0; i < T; ++i)
            o.ids[size_t(i)] = int((uint64_t(u * 37 + i * 13 + 3)) % uint64_t(cfg.vocab));
        o.state_len = T > 4 ? T - 4 : 1;
        o.question.assign(size_t(T), -1);
        for (int i = o.state_len; i < T; ++i) o.question[size_t(i)] = 1 + (i % 3);
        o.answer_slots.push_back(size_t(T - 1));
        if (T > 3) o.answer_slots.push_back(size_t(T - 4));
        o.option_ids = {1 + u, 20 + u, 60 + u, 100 + u};
    }
    owners[4].pre_cancelled = true;

    std::vector<Tp3OwnerResult> refs(owners.size());
    for (size_t u = 0; u < owners.size(); ++u) {
        if (owners[u].pre_cancelled) continue;
        std::vector<float> logits;
        CHECK(ref.forward_logits(owners[u].ids, owners[u].state_len, owners[u].question,
                                 owners[u].answer_slots, owners[u].option_ids, logits, err) ==
              Tp3Status::Ok);
        refs[u].status = Tp3Status::Ok;
        refs[u].logits = std::move(logits);
    }
    refs[4].status = Tp3Status::Cancelled;

    std::vector<Tp3OwnerResult> results[3];
    Tp3Status bst[3]{};
    std::thread th[3];
    for (int r = 0; r < 3; ++r) {
        th[r] = std::thread([&, r] {
            results[r].resize(owners.size());
            bst[r] = models[r].forward_logits_burst(
                owners, 24u, Clock::now() + std::chrono::seconds(5), &fabric, results[r], errs[r]);
        });
    }
    for (auto &t : th) t.join();
    for (int r = 0; r < 3; ++r) {
        CHECK(bst[r] == Tp3Status::Ok);
        for (size_t u = 0; u < owners.size(); ++u) {
            CHECK(results[r][u].status == refs[u].status);
            CHECK(bit_equal(results[r][u].logits, refs[u].logits));
        }
    }
    std::printf("small warm prefix + multi-batch sharded burst: 0 ULP\n");
}

static void test_guard_config_policy_boundaries() {
    hm_rdma_config_t rdma{};
    rdma.node_id = 1;
    rdma.link_count = 2;
    rdma.links[0].peer_id = 0;
    rdma.links[1].peer_id = 2;
    rdma.slots = 8;
    rdma.max_payload_bytes = 2048u * 7680u * 2u;
    hm_armor_tp3_config_t cfg{};
    cfg.model_dir = "unused";
    cfg.rank = 1;
    cfg.threads = 1;
    cfg.max_tokens = 2048;
    cfg.init_timeout_ms = 30000;
    cfg.rdma = &rdma;
    std::string err;

    rdma.collective_timeout_ns = HM_RDMA_DEFAULT_TIMEOUT_NS;  // 20 ms > 12 ms live cap
    CHECK(!valid_guard_config(cfg, err));
    rdma.collective_timeout_ns = 1000000u;
    CHECK(valid_guard_config(cfg, err));
    cfg.max_tokens = HM_ARMOR_DEFAULT_MAX_TOKENS;
    CHECK(valid_guard_config(cfg, err));
    cfg.max_tokens = HM_ARMOR_DEFAULT_MAX_TOKENS + 1;
    CHECK(!valid_guard_config(cfg, err));
    cfg.max_tokens = 32;
    CHECK(valid_guard_config(cfg, err));
    std::printf("guard config policy boundaries documented (20ms rejected, max_tokens<=2048)\n");
}

int main() {
    test_small_warm_prefix_and_multibatch_burst();
    test_guard_config_policy_boundaries();
    std::puts("test_tp3_review_edges: ok");
    return 0;
}
