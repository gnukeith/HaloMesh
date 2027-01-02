// Offline host-fixture smoke/oracle for the actual V1b vision dispatch.
// No hardware, native weights or production bypasses: kernel launches are
// recorded by vision_host stubs; the whole-encoder byte oracle is the
// independent CPU model already verified in vision_exact.hpp.
#include "vision_host.hpp"
#include "vision_exact.hpp"
#include "vision_v1b.hpp"

using namespace hmrt;
namespace {
constexpr uint32_t kVisionRows = 169; // 1x1 PNG -> 13x13 embedding rows
constexpr uint32_t kLlmRows = 25;     // ((13+2)/3)^2
struct Wire { bool unused = false; };
}

extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *, hm_rdma_inline_exchange_t *ex, uint64_t timeout) {
    CHECK(timeout && ex->length == 12);
    for (auto &peer : ex->peer) std::memcpy(peer, ex->local, ex->length);
    return HM_TRANSPORT_OK;
}
extern "C" hm_transport_status_t __wrap_hm_rdma_broadcast_bytes(
    hm_rdma_engine_t *, uint32_t, uint32_t, void *, size_t) {
    return HM_TRANSPORT_OK;
}

static void bind_fabric(hm_engine &e, Wire &w) {
    e.cfg.rank = 0;
    e.load_done = e.fabric.connected = e.fabric_ready = true;
    e.fabric.peer_link[0] = 1;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&w);
}

static bool all_zero(const std::vector<uint8_t> &v) {
    return std::all_of(v.begin(), v.end(), [](uint8_t x) { return x == 0; });
}
static size_t oracle_trace_diff(const vision_exact::StageTrace &a,
                                const vision_exact::StageTrace &b) {
    if (a.stages.size() != b.stages.size() || a.final.size() != b.final.size()) return SIZE_MAX;
    size_t d = 0;
    for (size_t i = 0; i < a.stages.size(); ++i) {
        if (a.stages[i].size() != b.stages[i].size()) return SIZE_MAX;
        for (size_t j = 0; j < a.stages[i].size(); ++j) d += a.stages[i][j] != b.stages[i][j];
    }
    for (size_t i = 0; i < a.final.size(); ++i) d += a.final[i] != b.final[i];
    return d;
}
static bool all_zero16(const std::vector<uint16_t> &v) {
    return std::all_of(v.begin(), v.end(), [](uint16_t x) { return x == 0; });
}
// Keep the cache-byte check byte-exact without relying on vector reinterpretation.
static bool cache_zero(Fixture &f) {
    for (uint16_t x : f.cache) if (x) return false;
    return true;
}

static void check_whole_encoder_oracle() {
    using namespace vision_exact;
    const Geometry g;
    vision_exact::Rng rng(0x6b1b2026ull);
    const BlockWeights w = make_weights(g, rng);
    const uint32_t tokens = 4, n_h = 2, n_w = 2, blocks = 32;
    std::vector<Bf> x(size_t(tokens) * g.hidden);
    for (auto &v : x) v = bf16_from_f32((rng.unit() - 0.5f) * 0.5f);
    const auto base = run_vision(g, w, x, tokens, n_h, n_w, blocks, false,
                                 AttentionMode::Strict);
    const auto base_dpp = run_vision(g, w, x, tokens, n_h, n_w, blocks, false,
                                     AttentionMode::Dpp);
    const auto fused_strict = run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                         AttentionMode::Strict);
    const auto fused_dpp = run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                      AttentionMode::Dpp);
    CHECK(oracle_trace_diff(base, base_dpp) == 0);
    CHECK(oracle_trace_diff(base, fused_strict) == 0);
    CHECK(oracle_trace_diff(base, fused_dpp) == 0);
    CHECK(!base.final.empty() && base.final == fused_strict.final);
    EpiloguePolicy no_res; no_res.round_residual = false;
    EpiloguePolicy no_w1; no_w1.round_w1 = false;
    EpiloguePolicy no_w2; no_w2.round_w2 = false;
    CHECK(oracle_trace_diff(base, run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                             AttentionMode::Dpp, no_res)) > 0);
    CHECK(oracle_trace_diff(base, run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                             AttentionMode::Dpp, no_w1)) > 0);
    CHECK(oracle_trace_diff(base, run_vision(g, w, x, tokens, n_h, n_w, blocks, true,
                                             AttentionMode::Dpp, no_w2)) > 0);
    std::printf("{\"stage\":\"cpu_oracle\",\"correct\":true,\"words\":%zu,"
                "\"negative_controls\":3}\n", base.final.size());
}

static void check_dispatch_yield_cleanup() {
    setenv("HALOMESH_VISION_V1B_FUSED", "0", 1);
    Fixture canonical;
    auto &ec = canonical.e;
    ec.vision_cache.capacity = 1;
    int h = 0, w = 0;
    auto &img = ec.pending_images.at(7).front();
    CHECK(vision_embed(ec, img, 0, 1024, h, w) == HM_ENGINE_OK);
    CHECK(h == 13 && w == 13);
    const auto canonical_kernels = kernels;
    const size_t canonical_launches = launches;
    CHECK(canonical_launches ==
          size_t(hmrt::vision_v1b::baseline_dispatches(kVisionRows)));
    {
        Wire wire;
        bind_fabric(ec, wire);
        CHECK(hm_engine_purge_scope(&ec, 12) == HM_ENGINE_OK);
    }
    CHECK(cache_zero(canonical) && all_zero(canonical.scratch) &&
          all_zero(canonical.upload) && all_zero16(canonical.rows));
    CHECK(ec.vision_stage.cursor == 0 && ec.vision_stage.next == 0 &&
          ec.pending_images.empty());

    setenv("HALOMESH_VISION_V1B_FUSED", "1", 1);
    Fixture fused;
    auto &ef = fused.e;
    ef.vision_cache.capacity = 1;
    kernels.clear();
    launches = 0;
    h = w = 0;
    CHECK(vision_embed(ef, ef.pending_images.at(7).front(), 0, 1024, h, w) == HM_ENGINE_OK);
    CHECK(h == 13 && w == 13);
    const auto fused_kernels = kernels;
    const size_t fused_launches = launches;
    CHECK(fused_launches == size_t(hmrt::vision_v1b::v1b_dispatches(kVisionRows, kLlmRows)));
    CHECK(fused_launches != canonical_launches);
    PrefixDigest expected{};
    CHECK(vision_key(ef.pending_images.at(7).front(), ef.manifest, 4u, expected));
    CHECK(ef.vision_cache.entries[0].used &&
          std::memcmp(ef.vision_cache.entries[0].digest.data(), expected.data(), 32) == 0);
    CHECK(all_zero(fused.scratch) && all_zero(fused.upload));
    CHECK(ef.vision_stage.cursor == 0 && ef.vision_stage.next == 0);
    {
        Wire wire;
        bind_fabric(ef, wire);
        CHECK(hm_engine_purge_scope(&ef, 12) == HM_ENGINE_OK);
    }
    CHECK(cache_zero(fused) && all_zero(fused.scratch) && all_zero(fused.upload) &&
          all_zero16(fused.rows) && ef.pending_images.empty());
    CHECK(ef.vision_stage.cursor == 0 && ef.vision_stage.next == 0);

    // Same V1b dispatch through the public layer-yield path, then cleanup.
    Fixture staged;
    auto &es = staged.e;
    es.vision_cache.capacity = 1;
    Wire wire;
    bind_fabric(es, wire);
    kernels.clear();
    launches = 0;
    uint64_t cursor = 0;
    uint32_t ready = 0;
    for (unsigned i = 0; i < 32; ++i) {
        CHECK(hm_engine_vision_slice(&es, 7, &cursor, &ready) == HM_ENGINE_OK);
        CHECK(ready == unsigned(i == 31));
        CHECK(es.vision_stage.next == i + 1);
    }
    CHECK(kernels == fused_kernels);
    CHECK(launches == fused_launches);
    CHECK(all_zero(staged.scratch) && all_zero(staged.upload));
    CHECK(es.vision_cache.entries[0].used &&
          std::memcmp(es.vision_cache.entries[0].digest.data(), expected.data(), 32) == 0);
    CHECK(hm_engine_purge_scope(&es, 12) == HM_ENGINE_OK);
    CHECK(cache_zero(staged) && all_zero(staged.scratch) && all_zero(staged.upload) &&
          all_zero16(staged.rows) && es.pending_images.empty());
    CHECK(es.vision_stage.cursor == 0 && es.vision_stage.next == 0);
    CHECK(staged.scratch == canonical.scratch && staged.upload == canonical.upload &&
          staged.cache == canonical.cache && staged.rows == canonical.rows);
    std::printf("{\"stage\":\"dispatch_yield\",\"correct\":true,"
                "\"v1b_launches\":%zu,\"baseline_launches\":%zu,"
                "\"yield_launches_equal\":true,\"cleanup_equal\":true}\n",
                fused_launches, canonical_launches);
}

int main() {
    check_whole_encoder_oracle();
    check_dispatch_yield_cleanup();
    std::puts("{\"stage\":\"end\",\"correct\":true}");
    return 0;
}
