#include "obl_tp2_page_router.hpp"
#include "obl_tp2_verifier.hpp"
#include "track4_obl_gpu_spec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace halomesh::track4;
namespace gpu = halomesh::track4_gpu;

namespace {

int g_checks = 0;

void check_impl(bool ok, const char *expr, int line) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

ModelDigest make_model_digest(uint8_t seed) {
    ModelDigest d{};
    for (size_t i = 0; i < d.bytes.size(); ++i) {
        d.bytes[i] = static_cast<uint8_t>((seed * 31u + i * 17u + 7u) & 0xFFu);
    }
    return d;
}

void make_deterministic_kv_row(uint64_t session_id, uint32_t gid, std::vector<uint8_t> &row) {
    uint64_t x = session_id * 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(gid) + 1u);
    for (size_t i = 0; i < row.size(); ++i) {
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        row[i] = static_cast<uint8_t>((x + i) & 0xFFu);
    }
}

uint32_t pin_owner_for(const SingleOwnerPageRouter &router, const SessionBinding &b,
                       uint32_t seq_len) {
    const SessionState *st = router.session(b);
    CHECK(st != nullptr && seq_len > 0u);
    const uint32_t pin_page = (seq_len - 1u) / router.config().page_tokens;
    CHECK(pin_page < st->pages.size());
    return st->pages[pin_page].owner;
}

// ---------------------------------------------------------------------------
// Existing v2 regression suite (router + verifier, excluding parking MAC).

void test_fixed_ratios_and_no_dynamic_waterfill() {
    {
        FixedInterleaver eq(PlacementRatio::equal_stripe());
        std::array<uint32_t, 3> cnt{0, 0, 0};
        for (uint32_t i = 0; i < 3265u; ++i) {
            const uint32_t o = eq.owner_for_index(i);
            CHECK(o == (i % 3u));
            cnt[o]++;
        }
        CHECK(cnt[0] == 1089u && cnt[1] == 1088u && cnt[2] == 1088u);
    }
    {
        FixedInterleaver bal8(PlacementRatio::balance_tp2_s8_cap110());
        for (uint32_t len : {10u, 50u, 100u, 500u, 1000u, 3265u}) {
            const auto sc = bal8.schedule(len, 0u);
            uint32_t r0 = 0u;
            for (uint32_t o : sc) {
                if (o == 0u) ++r0;
            }
            const uint32_t pct = (r0 * 100u) / len;
            CHECK(pct >= 38u && pct <= 52u);
        }
        const auto s1_sched = bal8.schedule(3265u, 0u);
        std::array<uint32_t, 3> cnt{0, 0, 0};
        for (uint32_t o : s1_sched) cnt[o]++;
        CHECK(cnt[0] == 1397u && cnt[1] == 934u && cnt[2] == 934u);
        CHECK((cnt[0] * 1000u) / 3265u == 427u);
        CHECK((cnt[0] * 100u) / 3265u < 45u);

        std::array<uint32_t, 3> total8{0, 0, 0};
        for (uint32_t s = 0; s < 8u; ++s) {
            const auto sc = bal8.schedule(3265u, static_cast<uint64_t>(s) * 3265u);
            for (uint32_t o : sc) total8[o]++;
        }
        CHECK(total8[0] == 11176u && total8[1] == 7472u && total8[2] == 7472u);
    }
    {
        FixedInterleaver bal16(PlacementRatio::balance_tp2_s16_cap122());
        const auto sched = bal16.schedule(52240u, 0u);
        std::array<uint32_t, 3> cnt{0, 0, 0};
        for (uint32_t o : sched) cnt[o]++;
        CHECK(cnt[0] == 19963u && cnt[1] == 15996u && cnt[2] == 16281u);

        const auto slice = bal16.schedule(17u, 3265u);
        for (size_t i = 0; i < slice.size(); ++i) {
            CHECK(slice[i] == bal16.owner_for_index(3265u + i));
            CHECK(slice[i] == bal16.owner_for_offset(3265u, i));
        }
    }
    {
        PlacementRatio huge{{1000000000000000ull, 2000000000000000ull, 3000000000000000ull},
                            "huge"};
        FixedInterleaver hi(huge);
        CHECK(hi.valid());
        const auto h_slice = hi.schedule(12u, 0u);
        std::array<uint32_t, 3> hc{0, 0, 0};
        for (uint32_t o : h_slice) hc[o]++;
        CHECK(hc[0] == 2u && hc[1] == 4u && hc[2] == 6u);

        const uint64_t big = (1ull << 60u);
        PlacementRatio near_max{{big, big, big + 1u}, "near-max"};
        FixedInterleaver nm(near_max);
        CHECK(nm.valid());
        CHECK(nm.owner_for_index(0u) == 0u);
        CHECK(nm.owner_for_index(1u) == 1u);
        CHECK(nm.owner_for_index(2u) == 2u);
        CHECK(nm.owner_for_index(299u) != 0u);
        CHECK(nm.owner_for_index(300u) == 0u);

        FixedInterleaver only0(PlacementRatio{{5, 0, 0}, "only0"});
        for (uint64_t i = 0; i < 7u; ++i) CHECK(only0.owner_for_index(i) == 0u);
        FixedInterleaver only2(PlacementRatio{{0, 0, 5}, "only2"});
        for (uint64_t i = 0; i < 7u; ++i) CHECK(only2.owner_for_index(i) == 2u);
        FixedInterleaver skip0(PlacementRatio{{0, 2, 3}, "skip0"});
        const auto s0 = skip0.schedule(5u, 0u);
        std::array<uint32_t, 3> c0{0, 0, 0};
        for (uint32_t o : s0) c0[o]++;
        CHECK(c0[0] == 0u && c0[1] == 2u && c0[2] == 3u);
    }
    {
        RouterConfig bad{};
        bad.page_tokens = 130u;
        SingleOwnerPageRouter r;
        CHECK(SingleOwnerPageRouter::create(bad, r) == GStatus::Invalid);
        bad = {};
        bad.max_context_tokens = 0u;
        CHECK(SingleOwnerPageRouter::create(bad, r) == GStatus::Invalid);
        bad = {};
        bad.rank_page_caps = {std::numeric_limits<uint32_t>::max(), 0u, 0u};
        bad.page_tokens = std::numeric_limits<uint32_t>::max();
        bad.block_tokens = 1u;
        bad.allocate_kv_storage = false;
        CHECK(SingleOwnerPageRouter::create(bad, r) == GStatus::Invalid);
    }
    {
        PlacementRatio overflow{{std::numeric_limits<uint64_t>::max(), 1u, 0u}, "overflow"};
        CHECK(!overflow.valid());
    }
    std::printf("[PASS] fixed ratios & interleaving\n");
}

void test_page_lifecycle_cow_inflight_poison() {
    RouterConfig cfg{};
    cfg.page_tokens = 128u;
    cfg.block_tokens = 8u;
    cfg.shortlist_k = 16u;
    cfg.max_context_tokens = 4096u;
    cfg.kv_row_bytes = kKvRowBytesG;
    cfg.rank_page_caps = {4u, 4u, 4u};
    cfg.ratio = PlacementRatio::equal_stripe();
    cfg.allocate_kv_storage = true;

    SingleOwnerPageRouter router;
    CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
    const ModelDigest model = make_model_digest(0x42u);

    SessionBinding parent{};
    CHECK(router.create_session(1001u, model, 1u, 130u, 0u, parent) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.used_pages(0u) == 1u && router.used_pages(1u) == 1u &&
          router.used_pages(2u) == 0u);

    std::vector<uint8_t> row_a(kKvRowBytesG, 0u);
    std::vector<uint8_t> row_b(kKvRowBytesG, 0u);
    make_deterministic_kv_row(1u, 129u, row_a);
    make_deterministic_kv_row(2u, 130u, row_b);
    CHECK(router.write_token(parent, 129u, 3.5f, row_a.data()) == GStatus::Ok);

    SessionBinding wrong_tenant = parent;
    wrong_tenant.tenant_id = 9999u;
    float dummy_score = 0.0f;
    CHECK(router.read_score(wrong_tenant, 129u, dummy_score) == GStatus::AuthMismatch);
    SessionBinding wrong_model = parent;
    wrong_model.model_digest = make_model_digest(0x99u);
    CHECK(router.read_score(wrong_model, 129u, dummy_score) == GStatus::AuthMismatch);
    CHECK(router.read_score(parent, 130u, dummy_score) == GStatus::Invalid);
    CHECK(router.write_token(parent, 130u, 1.0f, nullptr) == GStatus::Invalid);
    std::vector<uint8_t> stale_row = {0xAAu};
    CHECK(router.read_kv_row(parent, 130u, stale_row) == GStatus::Invalid && stale_row.empty());
    CHECK(router.session_owner_counts(wrong_tenant) == (std::array<uint32_t, 3>{0u, 0u, 0u}));
    CHECK(router.session_owner_counts(parent) == (std::array<uint32_t, 3>{1u, 1u, 0u}));

    SessionBinding child{};
    CHECK(router.fork_session(parent, 2u, child) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.write_token(child, 129u, 9.0f, row_b.data()) == GStatus::Capacity);
    CHECK(router.append_token(child, 7.0f, row_b.data()) == GStatus::Capacity);
    CHECK(router.reserve_cow_tail(child) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.append_token(child, 7.0f, row_b.data()) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());

    float parent_s = 0.0f;
    float child_s = 0.0f;
    CHECK(router.read_score(parent, 129u, parent_s) == GStatus::Ok && parent_s == 3.5f);
    CHECK(router.read_score(child, 129u, child_s) == GStatus::Ok && child_s == 3.5f);
    std::vector<uint8_t> read_parent_kv, read_child_kv;
    CHECK(router.read_kv_row(parent, 129u, read_parent_kv) == GStatus::Ok &&
          read_parent_kv == row_a);
    CHECK(router.read_kv_row(child, 129u, read_child_kv) == GStatus::Ok && read_child_kv == row_a);
    CHECK(router.read_kv_row(child, 130u, read_child_kv) == GStatus::Ok && read_child_kv == row_b);

    const PageHandle h0 = router.session(parent)->pages[0];
    uint64_t reader_tok = 0u;
    CHECK(router.acquire_reader(parent, h0, reader_tok) == GStatus::Ok && reader_tok != 0u);
    CHECK(router.release_session(parent) == GStatus::Ok);
    SessionBinding stale_parent = parent;
    stale_parent.generation += 1u;
    CHECK(router.release_session(parent) == GStatus::AuthMismatch);
    CHECK(router.release_session(child) == GStatus::Ok);
    CHECK(router.release_session(stale_parent) == GStatus::AuthMismatch);
    CHECK(router.verify_inverse_bijection());

    const PageMeta *m0 = router.inspect_page(h0);
    CHECK(m0 != nullptr && m0->pending_reclaim && !m0->live && !m0->poisoned &&
          m0->in_flight_readers == 1u);
    CHECK(router.used_pages(0u) == 1u);

    SessionBinding cross_sess = parent;
    cross_sess.session_id = child.session_id;
    CHECK(router.release_reader(wrong_tenant, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(wrong_model, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(cross_sess, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(stale_parent, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(parent, h0, reader_tok + 1u) == GStatus::AuthMismatch);
    CHECK(router.release_reader(parent, h0, 0u) == GStatus::AuthMismatch);
    CHECK(router.release_reader(parent, h0, reader_tok) == GStatus::Ok);
    CHECK(m0->poisoned && !m0->live && !m0->pending_reclaim &&
          m0->generation == h0.generation + 1u);
    CHECK(router.free_pages(0u) == 4u && router.free_pages(1u) == 4u &&
          router.free_pages(2u) == 4u);
    CHECK(router.release_reader(parent, h0, reader_tok) == GStatus::Invalid);
    CHECK(router.verify_inverse_bijection());

    SessionBinding third{};
    CHECK(router.create_session(1001u, model, 3u, 1u, 0u, third) == GStatus::Ok);
    uint64_t stale_tok = 999u;
    CHECK(router.acquire_reader(third, h0, stale_tok) == GStatus::AuthMismatch && stale_tok == 0u);
    CHECK(router.release_session(third) == GStatus::Ok);

    SessionBinding zero_s{};
    CHECK(router.create_session(1001u, model, 4u, 0u, 0u, zero_s) == GStatus::Ok);
    CHECK(router.append_token(zero_s, 2.0f, row_a.data()) == GStatus::Ok);
    CHECK(router.release_session(zero_s) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    std::printf("[PASS] page lifecycle\n");
}

void run_gather_parity_case(const PlacementRatio &ratio, uint32_t sessions, uint32_t seq_len,
                            uint32_t shortlist_k, int pattern, bool check_real_528b_kv) {
    const uint32_t pages_per_sess = (seq_len + 127u) / 128u;
    const uint32_t total_pages = sessions * pages_per_sess;
    RouterConfig cfg{};
    cfg.page_tokens = 128u;
    cfg.block_tokens = 8u;
    cfg.shortlist_k = shortlist_k;
    cfg.max_context_tokens = std::max(seq_len, 4096u);
    cfg.kv_row_bytes = check_real_528b_kv ? kKvRowBytesG : 0u;
    cfg.allocate_kv_storage = check_real_528b_kv;
    cfg.ratio = ratio;
    cfg.rank_page_caps = {total_pages + 4u, total_pages + 4u, total_pages + 4u};

    SingleOwnerPageRouter router;
    CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
    const ModelDigest model = make_model_digest(0x11u);

    std::vector<SessionBinding> bindings(sessions);
    std::vector<uint8_t> kv_row(check_real_528b_kv ? kKvRowBytesG : 0u);
    std::vector<std::vector<uint32_t>> multi_row_ids;
    std::mt19937 rng(20261230u + sessions * 97u + seq_len + static_cast<uint32_t>(pattern * 13));
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (uint32_t s = 0u; s < sessions; ++s) {
        CHECK(router.create_session(42u, model, s + 1u, seq_len,
                                    static_cast<uint64_t>(s) * pages_per_sess,
                                    bindings[s]) == GStatus::Ok);
        std::vector<float> scores(seq_len, 0.0f);
        for (uint32_t i = 0u; i < seq_len; ++i) {
            float sc = 0.0f;
            if (pattern == 0) {
                sc = dist(rng);
            } else if (pattern == 1) {
                const uint32_t bucket = (i * 37u + s * 11u) % 5u;
                if (bucket == 0u) sc = -0.0f;
                else if (bucket == 1u) sc = 0.0f;
                else if (bucket == 2u) sc = 1.5f;
                else if (bucket == 3u) sc = -1.5f;
                else sc = 1.5f;
            } else {
                const uint32_t lp = i / 128u;
                const uint32_t owner = router.session(bindings[s])->pages[lp].owner;
                sc = (owner == 0u) ? (100.0f + dist(rng)) : (-50.0f + dist(rng));
            }
            scores[i] = sc;
            if (check_real_528b_kv) make_deterministic_kv_row(s + 1u, i, kv_row);
            CHECK(router.write_token(bindings[s], i, sc,
                                     check_real_528b_kv ? kv_row.data() : nullptr) == GStatus::Ok);
        }

        std::array<GIndexFrame, 3> wire_frames;
        for (uint32_t r = 0u; r < 3u; ++r) {
            GIndexFrame raw{};
            CHECK(router.build_rank_g_index_frame(bindings[s], r, raw) == GStatus::Ok);
            std::vector<uint8_t> encoded;
            CHECK(encode_g_index_frame(raw, encoded));
            CHECK(decode_g_index_frame(encoded.data(), encoded.size(), shortlist_k,
                                       wire_frames[r]) == GStatus::Ok);
            for (uint32_t i = 0u; i < wire_frames[r].header.valid_count; ++i) {
                if (wire_frames[r].scores[i] == 0.0f) {
                    CHECK(std::bit_cast<uint32_t>(wire_frames[r].scores[i]) == 0u);
                }
            }
        }

        const uint32_t pin_owner = pin_owner_for(router, bindings[s], seq_len);
        std::vector<uint32_t> dist_asc, ref_asc;
        std::vector<ScoreEntry> dist_ranked, ref_ranked;
        CHECK(merge_g_index_frames(wire_frames, seq_len, shortlist_k, pin_owner, dist_asc,
                                   &dist_ranked) == GStatus::Ok);
        CHECK(reference_replicated_g_shortlist(scores, shortlist_k, 8u, ref_asc, &ref_ranked) ==
              GStatus::Ok);
        CHECK(dist_ranked.size() == ref_ranked.size());
        for (size_t i = 0; i < ref_ranked.size(); ++i) {
            CHECK(std::bit_cast<uint32_t>(dist_ranked[i].score) ==
                  std::bit_cast<uint32_t>(ref_ranked[i].score));
            CHECK(dist_ranked[i].global_id == ref_ranked[i].global_id);
        }
        CHECK(dist_asc == ref_asc);
        if (check_real_528b_kv) {
            std::vector<uint8_t> gathered;
            CHECK(router.gather_kv_rows_ordered(bindings[s], dist_asc, gathered) == GStatus::Ok);
            for (size_t i = 0; i < dist_asc.size(); ++i) {
                make_deterministic_kv_row(s + 1u, dist_asc[i], kv_row);
                CHECK(std::memcmp(gathered.data() + i * kKvRowBytesG, kv_row.data(),
                                  kKvRowBytesG) == 0);
            }
        }
        if (s < 4u) multi_row_ids.push_back(dist_asc);
    }
    const std::vector<uint32_t> u = build_sorted_union_ids(multi_row_ids);
    for (size_t i = 1; i < u.size(); ++i) CHECK(u[i] > u[i - 1]);
}

void test_g_gather_parity_matrix() {
    for (uint32_t s : {1u, 4u, 8u}) {
        for (uint32_t l : {1u, 7u, 2048u}) {
            run_gather_parity_case(PlacementRatio::equal_stripe(), s, l, kDefaultShortlistK, 0,
                                   true);
            run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), s, l,
                                   kDefaultShortlistK, 1, true);
            run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), s, l,
                                   kDefaultShortlistK, 2, false);
        }
    }
    run_gather_parity_case(PlacementRatio::equal_stripe(), 1u, 409600u, kDefaultShortlistK, 0,
                           false);
    run_gather_parity_case(PlacementRatio::equal_stripe(), 1u, 409647u, kDefaultShortlistK, 0,
                           true);
    run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), 4u, 409647u,
                           kDefaultShortlistK, 1, false);
    run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), 8u, 409647u,
                           kDefaultShortlistK, 2, false);
    run_gather_parity_case(PlacementRatio::balance_tp2_s16_cap122(), 1u, 524288u,
                           kDefaultShortlistK, 0, false);

    RouterConfig cfg{};
    cfg.shortlist_k = 4u;
    cfg.max_context_tokens = 1024u;
    cfg.kv_row_bytes = 0u;
    cfg.allocate_kv_storage = false;
    cfg.rank_page_caps = {8u, 8u, 8u};
    SingleOwnerPageRouter router;
    CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
    SessionBinding b{};
    CHECK(router.create_session(1u, make_model_digest(0x5u), 77u, 384u, 0u, b) == GStatus::Ok);
    for (uint32_t i = 0u; i < 384u; ++i) {
        CHECK(router.write_token(b, i, i < 128u ? 100.0f : -10.0f, nullptr) == GStatus::Ok);
    }
    CHECK(router.write_token(b, 300u, std::numeric_limits<float>::quiet_NaN(), nullptr) ==
          GStatus::Ok);
    std::array<GIndexFrame, 3> frames;
    CHECK(router.build_rank_g_index_frame(b, 0u, frames[0]) == GStatus::Ok);
    CHECK(router.build_rank_g_index_frame(b, 1u, frames[1]) == GStatus::Ok);
    CHECK(router.build_rank_g_index_frame(b, 2u, frames[2]) == GStatus::NonFinite);
    std::vector<uint32_t> merged;
    CHECK(merge_g_index_frames(frames, 384u, 4u, pin_owner_for(router, b, 384u), merged) ==
          GStatus::NonFinite);
    CHECK(merged.empty());
    std::printf("[PASS] G single-owner gather parity matrix\n");
}

void test_soa_and_verifier_v2() {
    static_assert(sizeof(SoaProposal24) == 288u);
    static_assert(sizeof(ProposalFrame24) == 304u);

    ProposalFrame24 src{};
    init_empty_proposal_frame(src, EngineStatus::Ok);
    src.stream_count = 8u;
    src.draft_depth = 3u;
    src.valid_count = 24u;
    for (uint32_t i = 0u; i < 24u; ++i) {
        src.payload.ids[i] = i * 100u + 7u;
        src.payload.qs[i] = static_cast<double>(i + 1u) / 32.0;
    }
    std::array<uint8_t, sizeof(ProposalFrame24)> wire{};
    CHECK(encode_proposal_frame24(src, 262144u, wire) == EngineStatus::Ok);
    ProposalFrame24 dst{};
    CHECK(decode_proposal_frame24(wire.data(), wire.size(), 262144u, dst) == EngineStatus::Ok);
    for (uint32_t i = 0u; i < 24u; ++i) {
        CHECK(dst.payload.ids[i] == src.payload.ids[i]);
        CHECK(std::bit_cast<uint64_t>(dst.payload.qs[i]) ==
              std::bit_cast<uint64_t>(src.payload.qs[i]));
    }

    const float inv_t = spec_inv_temp(0.6f);
    for (float peak : {20.0f, 25.0f, 40.0f}) {
        const float max_v = peak * inv_t;
        CHECK(sharded_softmax_prob(peak, inv_t, max_v, 1.0) == 1.0);
    }
    const double sub = std::numeric_limits<double>::denorm_min();
    const double u_max = std::nextafter(1.0, 0.0);
    bool accepted = false;
    CHECK(accept_token(sub, sub, u_max, accepted) == EngineStatus::Ok && accepted);
    uint32_t corr_id = kInvalidTokenId;
    CHECK(compute_correction_token({0.999999, 0.0}, {1.0, 0.0}, 0.5, corr_id) ==
          EngineStatus::Protocol);

    // 3-rank handshake + atomic rollback + P catch-up.
    Rank0Verifier r0;
    Rank1ProposerHost r1;
    Rank2ProposerPeer r2;
    r0.init(4u, 4u);
    r1.init(4u, 4u);
    r2.init(4u, 4u);
    const std::vector<std::vector<double>> p_rows = {
        {0.55, 0.25, 0.15, 0.05}, {0.10, 0.60, 0.20, 0.10},
        {0.25, 0.25, 0.40, 0.10}, {0.05, 0.15, 0.30, 0.50}};
    const std::vector<std::vector<double>> q_rows = {
        {0.20, 0.50, 0.20, 0.10}, {0.40, 0.20, 0.30, 0.10}, {0.25, 0.25, 0.10, 0.40}};
    std::vector<Rank1StreamDraft> drafts(4u);
    std::vector<StreamVerifyInputs> inputs(4u);
    for (uint32_t s = 0u; s < 4u; ++s) {
        drafts[s].stream_id = s;
        drafts[s].draft_ids = {0u, 1u, 2u};
        drafts[s].dense_q = q_rows;
        CHECK(r2.stage_draft_ids(s, drafts[s].draft_ids) == EngineStatus::Ok);
        inputs[s].target_p_rows = {p_rows[0], p_rows[1], p_rows[2]};
        inputs[s].bonus_p_row = p_rows[3];
        inputs[s].coins.u_corr = 0.1;
        inputs[s].coins.u_bonus = 0.9;
    }
    drafts[0].draft_ids[0] = 1u;
    CHECK(r2.stage_draft_ids(0u, drafts[0].draft_ids) == EngineStatus::Ok);
    inputs[0].coins.u_accept = {0.9, 0.0, 0.0};
    drafts[1].draft_ids[1] = 0u;
    CHECK(r2.stage_draft_ids(1u, drafts[1].draft_ids) == EngineStatus::Ok);
    inputs[1].coins.u_accept = {0.0, 0.5, 0.0};
    drafts[2].draft_ids[2] = 3u;
    CHECK(r2.stage_draft_ids(2u, drafts[2].draft_ids) == EngineStatus::Ok);
    inputs[2].coins.u_accept = {0.0, 0.0, 0.5};
    inputs[3].coins.u_accept = {0.0, 0.0, 0.0};

    ProposalFrame24 pf{};
    CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
    CommitBroadcast cb{};
    std::vector<RejectionRequest> reqs;
    std::vector<CorrectionReply> reps;
    CHECK(r0.verify_round(wire.data(), wire.size(), inputs, r1, r2, cb, &reqs, &reps) ==
          EngineStatus::Ok);
    CHECK(reqs.size() == 3u && reps.size() == 3u);
    CHECK(reqs[0].rejected_draft_id == 1u);
    CHECK(reqs[1].rejected_draft_id == 0u);
    CHECK(reqs[2].rejected_draft_id == 3u);
    CHECK(r0.committed_tokens == r1.committed_tokens);
    CHECK(r0.committed_tokens == r2.committed_tokens);

    // Accepted-step wire ID flip still fails closed with zero divergence.
    Rank0Verifier r0f;
    Rank1ProposerHost r1f;
    Rank2ProposerPeer r2f;
    r0f.init(2u, 1u);
    r1f.init(2u, 1u);
    r2f.init(2u, 1u);
    std::vector<Rank1StreamDraft> d1(1u);
    d1[0].stream_id = 0u;
    d1[0].draft_ids = {0u};
    d1[0].dense_q = {{0.5, 0.5}};
    CHECK(r2f.stage_draft_ids(0u, {0u}) == EngineStatus::Ok);
    CHECK(r1f.stage_and_encode(d1, pf, wire) == EngineStatus::Ok);
    put_u32_le(wire.data() + 16u, 1u);
    std::vector<StreamVerifyInputs> i1(1u);
    i1[0].target_p_rows = {{0.5, 0.5}};
    i1[0].bonus_p_row = {1.0, 0.0};
    i1[0].coins.u_accept = {0.0};
    CHECK(r0f.verify_round(wire.data(), wire.size(), i1, r1f, r2f, cb) == EngineStatus::Protocol);
    CHECK(r0f.committed_tokens[0].empty() && r1f.committed_tokens[0].empty() &&
          r2f.committed_tokens[0].empty());
    std::printf("[PASS] SoA codec & v2 verifier checks\n");
}

// ---------------------------------------------------------------------------
// Dedicated tests proving ALL 4 Neon Stage-1 hardening fixes (#1-#4).

void test_stage1_hardening_fixes() {
    // Fix 1a: reference_replicated_g_shortlist clamps reserve to scores.size() and widens math.
    {
        std::vector<uint32_t> asc;
        const GStatus st = reference_replicated_g_shortlist(
            {1.0f, 5.0f, 2.0f}, 4u, std::numeric_limits<uint32_t>::max(), asc);
        CHECK(st == GStatus::Ok);
        CHECK(asc == (std::vector<uint32_t>{0u, 1u, 2u}));
    }

    // Fix 1b: merge_g_index_frames validates headers/sizes before reserving on bogus expected_k.
    {
        std::array<GIndexFrame, 3> frames{};
        for (uint32_t r = 0u; r < 3u; ++r) {
            frames[r].header.rank_id = r;
            frames[r].header.seq_len = 10u;
            frames[r].header.shortlist_k = (1u << 30u);
        }
        std::vector<uint32_t> asc = {99u};
        CHECK(merge_g_index_frames(frames, 10u, (1u << 30u), 0u, asc) == GStatus::Invalid);
        CHECK(asc.empty());
    }

    // Fix 2: acquire_reader blocks same-tenant unrelated session while allowing forked session.
    {
        RouterConfig cfg{};
        cfg.rank_page_caps = {4u, 4u, 4u};
        cfg.allocate_kv_storage = false;
        SingleOwnerPageRouter r;
        CHECK(SingleOwnerPageRouter::create(cfg, r) == GStatus::Ok);
        const ModelDigest m = make_model_digest(0x7u);
        SessionBinding sess_a{}, sess_b{}, fork_a{};
        CHECK(r.create_session(7u, m, 200u, 16u, 0u, sess_a) == GStatus::Ok);
        CHECK(r.create_session(7u, m, 201u, 16u, 0u, sess_b) == GStatus::Ok);
        CHECK(r.fork_session(sess_a, 202u, fork_a) == GStatus::Ok);

        const PageHandle ha = r.session(sess_a)->pages[0];
        uint64_t tok = 123u;
        // Unrelated same-tenant session B must fail closed.
        CHECK(r.acquire_reader(sess_b, ha, tok) == GStatus::AuthMismatch && tok == 0u);
        // Forked session sharing ha at the exact same logical_page must succeed.
        CHECK(r.acquire_reader(fork_a, ha, tok) == GStatus::Ok && tok != 0u);
        CHECK(r.release_reader(fork_a, ha, tok) == GStatus::Ok);
        CHECK(r.release_session(fork_a) == GStatus::Ok);
        CHECK(r.release_session(sess_b) == GStatus::Ok);
        CHECK(r.release_session(sess_a) == GStatus::Ok);
        CHECK(r.verify_inverse_bijection());
    }

    // Fix 3: RejectionRequest reuses offset 12 for rejected_draft_id; catches rejected-step flips.
    {
        Rank0Verifier r0;
        Rank1ProposerHost r1;
        Rank2ProposerPeer r2;
        r0.init(2u, 1u);
        r1.init(2u, 1u);
        r2.init(2u, 1u);
        std::vector<Rank1StreamDraft> drafts(1u);
        drafts[0].stream_id = 0u;
        drafts[0].draft_ids = {0u};
        drafts[0].dense_q = {{0.8, 0.2}};
        CHECK(r2.stage_draft_ids(0u, {0u}) == EngineStatus::Ok);
        ProposalFrame24 pf{};
        std::array<uint8_t, sizeof(ProposalFrame24)> wire{};
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        // Flip wire id 0 -> 1 so step 0 REJECTS (p[1]=0.1 < q=0.8, u=0.9).
        put_u32_le(wire.data() + 16u, 1u);
        std::vector<StreamVerifyInputs> inp(1u);
        inp[0].target_p_rows = {{0.9, 0.1}};
        inp[0].bonus_p_row = {1.0, 0.0};
        inp[0].coins.u_accept = {0.9};
        inp[0].coins.u_corr = 0.5;
        CommitBroadcast cb{};
        CHECK(r0.verify_round(wire.data(), wire.size(), inp, r1, r2, cb) == EngineStatus::Protocol);
        CHECK(cb.status == static_cast<uint32_t>(EngineStatus::Protocol));
        CHECK(r0.committed_tokens[0].empty() && r1.committed_tokens[0].empty() &&
              r2.committed_tokens[0].empty());

        // Wire codec check: offset 12 stores rejected_draft_id, total size stays 24 + V * 8.
        RejectionRequest rq{0u, 0u, 1u, 0.25, {0.5, 0.5}};
        std::vector<uint8_t> rq_wire;
        CHECK(encode_rejection_request(rq, 2u, rq_wire) == EngineStatus::Ok);
        CHECK(rq_wire.size() == 24u + 16u);
        CHECK(get_u32_le(rq_wire.data() + 12u) == 1u);
        RejectionRequest dec{};
        CHECK(decode_rejection_request(rq_wire.data(), rq_wire.size(), 2u, dec) ==
              EngineStatus::Ok);
        CHECK(dec.rejected_draft_id == 1u);
        put_u32_le(rq_wire.data() + 12u, 2u); // OOV rejected_draft_id
        CHECK(decode_rejection_request(rq_wire.data(), rq_wire.size(), 2u, dec) ==
              EngineStatus::Protocol);
        RejectionRequest bad_rq = rq;
        bad_rq.rejected_draft_id = kInvalidTokenId;
        CHECK(encode_rejection_request(bad_rq, 2u, rq_wire) == EngineStatus::Protocol);
    }

    // Fix 4a: fork_session clears out_binding on failure.
    {
        RouterConfig cfg{};
        cfg.rank_page_caps = {4u, 4u, 4u};
        cfg.allocate_kv_storage = false;
        SingleOwnerPageRouter r;
        CHECK(SingleOwnerPageRouter::create(cfg, r) == GStatus::Ok);
        SessionBinding out{};
        out.tenant_id = 123u;
        out.session_id = 456u;
        out.generation = 789u;
        SessionBinding missing{};
        missing.tenant_id = 999u;
        missing.session_id = 999u;
        missing.generation = 1u;
        CHECK(r.fork_session(missing, 2u, out) == GStatus::AuthMismatch);
        CHECK(out.tenant_id == 0u && out.session_id == 0u && out.generation == 0u);
    }

    // Fix 4b: FixedTokenBuffer + pre-allocated capacity enforcement in validate_commit/commit_validated.
    {
        FixedTokenBuffer buf(2u);
        CHECK(buf.capacity() == 2u && buf.remaining() == 2u && buf.empty());
        CHECK(buf.append_noexcept(10u));
        CHECK(buf.append_noexcept(20u));
        CHECK(!buf.append_noexcept(30u)); // Strictly refuses overflow, zero throw, zero alloc.
        CHECK(buf.size() == 2u && buf[0] == 10u && buf[1] == 20u);

        // Moved-from state must reset size/capacity to 0 (and self-move stays intact).
        FixedTokenBuffer moved_ctor(std::move(buf));
        CHECK(buf.size() == 0u && buf.capacity() == 0u && buf.empty() && buf.remaining() == 0u);
        CHECK(buf.data() == nullptr && buf.begin() == buf.end());
        FixedTokenBuffer copy_of_moved(buf);
        CHECK(copy_of_moved.size() == 0u && copy_of_moved.empty());
        CHECK(moved_ctor.size() == 2u && moved_ctor[0] == 10u && moved_ctor[1] == 20u);

        FixedTokenBuffer moved_assign(1u);
        CHECK(moved_assign.append_noexcept(99u));
        moved_assign = std::move(moved_ctor);
        CHECK(moved_ctor.size() == 0u && moved_ctor.capacity() == 0u && moved_ctor.empty());
        CHECK(moved_assign.size() == 2u && moved_assign[0] == 10u && moved_assign[1] == 20u);

        FixedTokenBuffer *self_ptr = &moved_assign;
        moved_assign = std::move(*self_ptr);
        CHECK(moved_assign.size() == 2u && moved_assign.capacity() == 2u &&
              moved_assign[0] == 10u && moved_assign[1] == 20u);

        Rank0Verifier r0;
        Rank1ProposerHost r1;
        Rank2ProposerPeer r2;
        r0.init(4u, 1u, 1u); // Cap = 1 token per stream.
        r1.init(4u, 1u, 1u);
        r2.init(4u, 1u, 1u);
        std::vector<Rank1StreamDraft> drafts(1u);
        drafts[0].stream_id = 0u;
        drafts[0].draft_ids = {0u};
        drafts[0].dense_q = {{0.5, 0.5, 0.0, 0.0}};
        CHECK(r2.stage_draft_ids(0u, {0u}) == EngineStatus::Ok);
        ProposalFrame24 pf{};
        std::array<uint8_t, sizeof(ProposalFrame24)> wire{};
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        std::vector<StreamVerifyInputs> inp(1u);
        inp[0].target_p_rows = {{0.5, 0.5, 0.0, 0.0}};
        inp[0].bonus_p_row = {0.0, 0.0, 1.0, 0.0};
        inp[0].coins.u_accept = {0.0}; // Needs 2 tokens (1 draft + 1 bonus) > cap 1!
        CommitBroadcast cb{};
        CHECK(r0.verify_round(wire.data(), wire.size(), inp, r1, r2, cb) == EngineStatus::Capacity);
        CHECK(r0.committed_tokens[0].empty() && r1.committed_tokens[0].empty() &&
              r2.committed_tokens[0].empty());
        static_assert(noexcept(r0.commit_validated(cb)));
        static_assert(noexcept(r1.commit_validated(cb)));
        static_assert(noexcept(r2.commit_validated(cb)));
    }
    std::printf("[PASS] Stage-1 hardening fixes #1a/#1b/#2/#3/#4a/#4b\n");
}

// ---------------------------------------------------------------------------
// Track 4 GPU spec / zero-FP64 bit helpers / CPU oracle unit & adversarial tests.

void test_gpu_spec_bit_helpers_and_bf16() {
    // Exhaustive all 65,536 BF16 bit patterns widen identically to IEEE FP32.
    for (uint32_t b = 0u; b < 65536u; ++b) {
        const float f = gpu::t4_bf16_to_f32(static_cast<uint16_t>(b));
        CHECK(std::bit_cast<uint32_t>(f) == (b << 16u));
    }

    // f32_to_f64_bits exact parity across specials, subnormals, and 100k random finite floats.
    const uint32_t f32_specials[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu, 0x00800000u,
        0x3F800000u, 0x3F7FFFFFu, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u};
    for (uint32_t u : f32_specials) {
        const float f = std::bit_cast<float>(u);
        const uint64_t got = gpu::t4_f32_to_f64_bits(f);
        if (u == 0x80000000u) {
            CHECK(got == 0ull); // -0.0f intentionally folds to +0.0.
        } else if (u == 0x7FC00000u) {
            CHECK((got & 0x7FF0000000000000ull) == 0x7FF0000000000000ull &&
                  (got & 0x000FFFFFFFFFFFFFull) != 0ull);
        } else {
            CHECK(got == std::bit_cast<uint64_t>(static_cast<double>(f)));
        }
    }
    for (uint32_t i = 0u; i < 100000u; ++i) {
        const uint64_t h = gpu::t4_splitmix64(0xF3264ull + i);
        uint32_t u = static_cast<uint32_t>(h) & 0x7FFFFFFFu; // non-negative
        if ((u & 0x7F800000u) == 0x7F800000u) u ^= 0x00800000u;
        const float f = std::bit_cast<float>(u);
        CHECK(gpu::t4_f32_to_f64_bits(f) == std::bit_cast<uint64_t>(static_cast<double>(f)));
    }

    // f64_mul_rne_bits exact bit-for-bit parity against native double multiply (100k+ cases).
    const double edge_a[] = {
        0.0,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::denorm_min() * 3.0,
        std::numeric_limits<double>::min(),
        std::nextafter(std::numeric_limits<double>::min(), 0.0),
        0.5,
        std::nextafter(1.0, 0.0),
        1.0 / 3.0,
        1.0 / 7.0,
        1e-200,
        1e-160,
        1e-308,
    };
    const double edge_b[] = {
        0.0,
        1.0,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::denorm_min() * 5.0,
        std::numeric_limits<double>::min(),
        std::nextafter(std::numeric_limits<double>::min(), 0.0),
        0.5,
        0.75,
        std::nextafter(1.0, 0.0),
        1.0 / 3.0,
        1e-150,
        1e-308,
    };
    for (double a : edge_a) {
        for (double b : edge_b) {
            if (!(a >= 0.0 && a < 1.0 && b >= 0.0 && b <= 1.0)) continue;
            const uint64_t got =
                gpu::t4_f64_mul_rne_bits(std::bit_cast<uint64_t>(a), std::bit_cast<uint64_t>(b));
            const uint64_t want = std::bit_cast<uint64_t>(a * b);
            CHECK(got == want);
        }
    }
    for (uint32_t i = 0u; i < 100000u; ++i) {
        const uint64_t ha = gpu::t4_splitmix64(0xAAA000ull + i);
        const uint64_t hb = gpu::t4_splitmix64(0xBBB000ull + i);
        uint64_t a_bits = ha % 0x3FF0000000000000ull; // [0, 1.0)
        uint64_t b_bits = hb % 0x3FF0000000000001ull; // [0, 1.0]
        if ((i & 3u) == 0u) a_bits &= 0x001FFFFFFFFFFFFFull; // Heavy subnormals & min-normal.
        if ((i & 7u) == 0u) b_bits &= 0x001FFFFFFFFFFFFFull;
        const double a = std::bit_cast<double>(a_bits);
        const double b = std::bit_cast<double>(b_bits);
        CHECK(gpu::t4_f64_mul_rne_bits(a_bits, b_bits) == std::bit_cast<uint64_t>(a * b));
    }

    // t4_accept_token_f64bits matches obl_tp2_verifier.hpp::accept_token bit-for-bit.
    const double sub = std::numeric_limits<double>::denorm_min();
    const double u_max = std::nextafter(1.0, 0.0);
    uint32_t acc = 0u;
    CHECK(gpu::t4_accept_token_f64bits(std::bit_cast<uint64_t>(sub), std::bit_cast<uint64_t>(sub),
                                       std::bit_cast<uint64_t>(u_max), acc) == gpu::kGStatusOk);
    CHECK(acc == 1u);
    CHECK(gpu::t4_accept_token_f64bits(std::bit_cast<uint64_t>(0.5), 0ull,
                                       std::bit_cast<uint64_t>(0.1),
                                       acc) == gpu::kGStatusProtocol);
    CHECK(gpu::t4_accept_token_f64bits(std::bit_cast<uint64_t>(0.5),
                                       std::bit_cast<uint64_t>(-0.1),
                                       std::bit_cast<uint64_t>(0.1),
                                       acc) == gpu::kGStatusProtocol);
    CHECK(gpu::t4_accept_token_f64bits(std::bit_cast<uint64_t>(0.5),
                                       std::bit_cast<uint64_t>(1.1),
                                       std::bit_cast<uint64_t>(0.1),
                                       acc) == gpu::kGStatusProtocol);
    CHECK(gpu::t4_accept_token_f64bits(std::bit_cast<uint64_t>(0.5),
                                       std::bit_cast<uint64_t>(std::numeric_limits<double>::quiet_NaN()),
                                       std::bit_cast<uint64_t>(0.1),
                                       acc) == gpu::kGStatusProtocol);
    CHECK(gpu::t4_accept_token_f64bits(std::bit_cast<uint64_t>(0.5),
                                       std::bit_cast<uint64_t>(0.5),
                                       std::bit_cast<uint64_t>(1.0),
                                       acc) == gpu::kGStatusProtocol);
    std::printf("[PASS] GPU spec zero-FP64 bit helpers (65,536 BF16, 100k f32->f64, 100k f64_mul_rne)\n");
}

void test_gpu_spec_validators_and_oracles() {
    // Launch parameter validators reject invalid inputs fail-closed.
    CHECK(gpu::validate_g_block_max_launch(0u, 409600u, 1600u, 256u, 8u, 0u, 0u, 0u, false) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::validate_g_block_max_launch(17u, 409600u, 1600u, 256u, 8u, 0u, 0u, 0u, false) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::validate_g_block_max_launch(1u, 409647u, 1600u, 256u, 8u, 0u, 0u, 0u, false) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::validate_g_block_max_launch(1u, 409647u, 1601u, 128u, 8u, 0u, 0u, 0u, false) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::validate_g_block_max_launch(1u, 409647u, 1601u, 256u, 8u, 3u, 0u, 0u, false) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::validate_g_block_max_launch(1u, 409647u, 1601u, 256u, 8u, 0u, 100u, 100u, true) ==
          gpu::kGStatusOk);
    CHECK(gpu::validate_softmax_launch(16u, 4u, 87382u, 43690u, 131072u, 1.0f / 0.6f) ==
          gpu::kGStatusOk);
    CHECK(gpu::validate_softmax_launch(16u, 4u, 87382u, 43691u, 131072u, 1.0f / 0.6f) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::validate_softmax_launch(1u, 1u, 0u, 10u, 10u, 0.0f) == gpu::kGStatusInvalid);
    CHECK(gpu::validate_softmax_launch(1u, 1u, 0u, gpu::kMaxVocab, gpu::kMaxVocab, 1.0f) ==
          gpu::kGStatusOk);
    CHECK(gpu::validate_softmax_launch(1u, 1u, 0u, gpu::kMaxVocab + 1u, gpu::kMaxVocab + 1u,
                                       1.0f) == gpu::kGStatusInvalid);
    CHECK(gpu::validate_softmax_launch(1u, 1u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 1.0f) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::validate_reduce3_launch(16u, 4u, 3u) == gpu::kGStatusOk);
    CHECK(gpu::validate_reduce3_launch(16u, 4u, 2u) == gpu::kGStatusInvalid);

    // Pre-allocation paged_pool_host_bytes matches exact PagedPoolHost vector bytes.
    const auto eq = PlacementRatio::equal_stripe();
    {
        const uint32_t s = 16u, l = gpu::kContext409647;
        std::vector<float> dummy(size_t(s) * l, 0.0f);
        gpu::PagedPoolHost paged;
        CHECK(gpu::build_paged_pool_from_contig(dummy.data(), s, l, eq, true, 1u, paged) ==
              gpu::kGStatusOk);
        size_t actual_bytes =
            (paged.page_handles.size() + paged.out_page_slots.size()) * sizeof(uint32_t) +
            paged.page_owners.size();
        for (uint32_t r = 0u; r < 3u; ++r) actual_bytes += paged.pools[r].size() * sizeof(float);
        CHECK(gpu::paged_pool_host_bytes(s, l) == actual_bytes);
    }

    // Shared error-rank merge helper: Invalid(1) > Protocol(9) > NonFinite(10) > Ok(0).
    CHECK(gpu::merge_err_status(gpu::kGStatusOk, gpu::kGStatusNonFinite) ==
          gpu::kGStatusNonFinite);
    CHECK(gpu::merge_err_status(gpu::kGStatusOk, gpu::kGStatusProtocol) == gpu::kGStatusProtocol);
    CHECK(gpu::merge_err_status(gpu::kGStatusOk, gpu::kGStatusInvalid) == gpu::kGStatusInvalid);
    CHECK(gpu::merge_err_status(gpu::kGStatusProtocol, gpu::kGStatusNonFinite) ==
          gpu::kGStatusProtocol);
    CHECK(gpu::merge_err_status(gpu::kGStatusNonFinite, gpu::kGStatusProtocol) ==
          gpu::kGStatusProtocol);
    CHECK(gpu::merge_err_status(gpu::kGStatusInvalid, gpu::kGStatusProtocol) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::merge_err_status(gpu::kGStatusProtocol, gpu::kGStatusInvalid) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::merge_err_status(gpu::kGStatusInvalid, gpu::kGStatusNonFinite) ==
          gpu::kGStatusInvalid);
    CHECK(gpu::merge_err_status(gpu::kGStatusNonFinite, gpu::kGStatusInvalid) ==
          gpu::kGStatusInvalid);

    // Paged G block-max oracle matches contiguous oracle bit-for-bit across L=409600 & 409647.
    for (uint32_t l : {1u, 7u, 255u, 256u, 257u, gpu::kContext409600, gpu::kContext409647}) {
        std::vector<float> scores(l, 0.0f);
        gpu::fill_g_scores_mixed(scores.data(), l, 0xABC000ull + l);
        gpu::PagedPoolHost paged;
        CHECK(gpu::build_paged_pool_from_contig(scores.data(), 1u, l, eq, true, 77u + l, paged) ==
              gpu::kGStatusOk);
        std::vector<gpu::GBlockPeak> contig_peaks;
        CHECK(gpu::oracle_contig_block_max(scores.data(), 1u, l, contig_peaks) == gpu::kGStatusOk);
        std::array<std::vector<gpu::GBlockPeak>, 3> rank_peaks;
        for (uint32_t r = 0u; r < 3u; ++r) {
            CHECK(gpu::oracle_paged_block_max(paged.pools[r].data(), paged.pool_pages[r],
                                              paged.page_handles.data(), paged.page_owners.data(),
                                              paged.out_page_slots.data(), 1u, l, paged.num_pages,
                                              r, paged.out_pages[r],
                                              rank_peaks[r]) == gpu::kGStatusOk);
        }
        std::array<const gpu::GBlockPeak *, 3> rptrs{rank_peaks[0].data(), rank_peaks[1].data(),
                                                     rank_peaks[2].data()};
        std::vector<gpu::GBlockPeak> merged;
        std::vector<uint32_t> asc_b, ranked_b, bits_b;
        CHECK(gpu::oracle_merge_peaks_and_shortlist(
                  scores.data(), l, gpu::kShortlistK, rptrs, paged.out_pages,
                  paged.out_page_slots.data(), paged.page_owners.data(), merged, asc_b, ranked_b,
                  bits_b) == gpu::kGStatusOk);
        CHECK(merged.size() == contig_peaks.size());
        for (size_t i = 0; i < merged.size(); ++i) {
            CHECK(gpu::t4_f32_bits(merged[i].peak) == gpu::t4_f32_bits(contig_peaks[i].peak));
            CHECK(merged[i].global_block_id == contig_peaks[i].global_block_id);
        }
    }

    // Non-finite tail poison past L=409647 stays Ok; non-finite inside L fails closed with 10.
    {
        const uint32_t l = gpu::kContext409647;
        std::vector<float> scores(l, -1.0f);
        scores[600] = gpu::t4_bits_f32(gpu::kQuietNaNBits);
        gpu::PagedPoolHost paged;
        CHECK(gpu::build_paged_pool_from_contig(scores.data(), 1u, l, eq, false, 1u, paged) ==
              gpu::kGStatusOk);
        std::vector<gpu::GBlockPeak> out;
        CHECK(gpu::oracle_paged_block_max(paged.pools[2].data(), paged.pool_pages[2],
                                          paged.page_handles.data(), paged.page_owners.data(),
                                          paged.out_page_slots.data(), 1u, l, paged.num_pages, 2u,
                                          paged.out_pages[2], out) == gpu::kGStatusNonFinite);
        scores[600] = 2.0f;
        CHECK(gpu::build_paged_pool_from_contig(scores.data(), 1u, l, eq, false, 1u, paged,
                                                gpu::t4_bits_f32(gpu::kPosInfBits)) ==
              gpu::kGStatusOk);
        CHECK(gpu::oracle_paged_block_max(paged.pools[1].data(), paged.pool_pages[1],
                                          paged.page_handles.data(), paged.page_owners.data(),
                                          paged.out_page_slots.data(), 1u, l, paged.num_pages, 1u,
                                          paged.out_pages[1], out) == gpu::kGStatusOk);
    }

    // Sharded softmax oracle vs double std::exp oracle at full V=131072.
    {
        const uint32_t s = 2u, k = 4u, rows = s * k;
        const float inv_t = spec_inv_temp(0.6f);
        std::vector<float> full(size_t(rows) * gpu::kVocabTotal, 0.0f);
        std::vector<uint32_t> tids(rows, 0u);
        std::vector<gpu::SoaProposal24Bits> chunks(1u);
        std::vector<uint64_t> ubits(rows, 0ull);
        std::vector<gpu::SoftmaxPartial> partials(size_t(3) * rows);
        double max_f64_diff = 0.0;
        for (uint32_t row = 0u; row < rows; ++row) {
            gpu::fill_logits_mixed_f32(full.data() + size_t(row) * gpu::kVocabTotal,
                                       gpu::kVocabTotal, 0x9000u + row);
            const uint32_t owner = row % 3u;
            const uint32_t tid =
                gpu::rank_vocab_start(owner) + ((row * 97u + 13u) % gpu::rank_vocab_len(owner));
            full[size_t(row) * gpu::kVocabTotal + tid] = (row == 0u) ? 20.0f : 11.5f;
            tids[row] = tid;
            chunks[0].ids[row] = tid;
            chunks[0].q_bits[row] = std::bit_cast<uint64_t>(0.01);
            ubits[row] = std::bit_cast<uint64_t>(0.25);
            for (uint32_t r = 0u; r < 3u; ++r) {
                const uint32_t vs = gpu::rank_vocab_start(r);
                const uint32_t vl = gpu::rank_vocab_len(r);
                const float *rp = full.data() + size_t(row) * gpu::kVocabTotal + vs;
                partials[size_t(r) * rows + row] = gpu::oracle_sharded_softmax_partial_f32(
                    [&](uint32_t i) { return rp[i]; }, vs, vl, tid, inv_t);
            }
        }
        std::vector<gpu::SoftmaxReduceOut> r_out;
        std::vector<gpu::StreamAcceptSummary> s_out;
        CHECK(gpu::oracle_sharded_softmax_reduce3(partials.data(), s, k, chunks.data(), 1u,
                                                  ubits.data(), tids.data(), r_out,
                                                  s_out) == gpu::kGStatusOk);
        for (uint32_t row = 0u; row < rows; ++row) {
            std::vector<float> vrow(full.begin() + static_cast<std::ptrdiff_t>(size_t(row) * gpu::kVocabTotal),
                                    full.begin() + static_cast<std::ptrdiff_t>(size_t(row + 1u) * gpu::kVocabTotal));
            std::vector<double> probs;
            double total = 0.0;
            CHECK(compute_softmax_row(vrow, inv_t, probs, total) == EngineStatus::Ok);
            const double diff =
                std::fabs(static_cast<double>(r_out[row].p_exact) - probs[tids[row]]);
            if (diff > max_f64_diff) max_f64_diff = diff;
            CHECK(diff <= 1e-5);
        }
        // Empty shard edge case (Rank 2 v_local == 0, V == 8).
        std::vector<float> tiny = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        std::array<gpu::SoftmaxPartial, 3> tp{
            gpu::oracle_sharded_softmax_partial_f32([&](uint32_t i) { return tiny[i]; }, 0u, 4u,
                                                    7u, 1.0f),
            gpu::oracle_sharded_softmax_partial_f32([&](uint32_t i) { return tiny[4u + i]; }, 4u,
                                                    4u, 7u, 1.0f),
            gpu::oracle_sharded_softmax_partial_f32([&](uint32_t) { return 0.0f; }, 8u, 0u, 7u,
                                                    1.0f)};
        gpu::SoaProposal24Bits tch{};
        tch.ids[0] = 7u;
        tch.q_bits[0] = std::bit_cast<uint64_t>(0.5);
        const uint64_t tub = std::bit_cast<uint64_t>(0.1);
        const uint32_t ttid = 7u;
        CHECK(gpu::oracle_sharded_softmax_reduce3(tp.data(), 1u, 1u, &tch, 1u, &tub, &ttid, r_out,
                                                  s_out) == gpu::kGStatusOk);
        CHECK(r_out[0].accepted == 1u && s_out[0].accepted_count == 1u);

        // Non-finite logit on Rank 2 fails closed with 10.
        tp[2].has_nonfinite = 1u;
        CHECK(gpu::oracle_sharded_softmax_reduce3(tp.data(), 1u, 1u, &tch, 1u, &tub, &ttid, r_out,
                                                  s_out) == gpu::kGStatusNonFinite);
        CHECK(s_out[0].status == gpu::kGStatusNonFinite && s_out[0].accepted_count == 0u);

        // Draft ID mismatch fails closed with Invalid(1), outranking NonFinite.
        tp[2].has_nonfinite = 0u;
        tch.ids[0] = 6u;
        CHECK(gpu::oracle_sharded_softmax_reduce3(tp.data(), 1u, 1u, &tch, 1u, &tub, &ttid, r_out,
                                                  s_out) == gpu::kGStatusInvalid);

        // Multi-step error precedence in oracle_sharded_softmax_reduce3 (both orders).
        {
            const std::array<gpu::SoftmaxPartial, 3> ok_row = {
                gpu::SoftmaxPartial{1.0f, 2.0f, 1.0f, 1u, 0u},
                gpu::SoftmaxPartial{1.0f, 2.0f, 1.0f, 0u, 0u},
                gpu::SoftmaxPartial{1.0f, 2.0f, 1.0f, 0u, 0u}};
            const std::array<gpu::SoftmaxPartial, 3> nf_row = {
                gpu::SoftmaxPartial{-1.0f, 0.0f, 0.0f, 0u, 0u},
                gpu::SoftmaxPartial{-1.0f, 0.0f, 0.0f, 0u, 0u},
                gpu::SoftmaxPartial{-1.0f, 0.0f, 0.0f, 0u, 1u}};
            auto check_two_step = [&](const std::array<gpu::SoftmaxPartial, 3> &step0,
                                      const std::array<gpu::SoftmaxPartial, 3> &step1,
                                      uint32_t id0, uint64_t q0, uint32_t id1, uint64_t q1,
                                      uint32_t want) {
                std::array<gpu::SoftmaxPartial, 6> two{};
                for (uint32_t r = 0u; r < 3u; ++r) {
                    two[size_t(r) * 2u + 0u] = step0[r];
                    two[size_t(r) * 2u + 1u] = step1[r];
                }
                gpu::SoaProposal24Bits ch2{};
                ch2.ids[0] = id0;
                ch2.q_bits[0] = q0;
                ch2.ids[1] = id1;
                ch2.q_bits[1] = q1;
                const uint64_t u2[2] = {std::bit_cast<uint64_t>(0.1),
                                        std::bit_cast<uint64_t>(0.1)};
                const uint32_t t2[2] = {0u, 1u};
                CHECK(gpu::oracle_sharded_softmax_reduce3(two.data(), 1u, 2u, &ch2, 1u, u2, t2,
                                                          r_out, s_out) == want);
                CHECK(s_out[0].status == want);
            };
            const uint64_t q_ok = std::bit_cast<uint64_t>(0.5);
            // Protocol(9) + NonFinite(10) in both step orders -> Protocol(9).
            check_two_step(ok_row, nf_row, 0u, 0ull, 1u, q_ok, gpu::kGStatusProtocol);
            check_two_step(nf_row, ok_row, 0u, q_ok, 1u, 0ull, gpu::kGStatusProtocol);
            // Invalid(1) + Protocol(9) in both step orders -> Invalid(1).
            check_two_step(ok_row, ok_row, 99u, q_ok, 1u, 0ull, gpu::kGStatusInvalid);
            check_two_step(ok_row, ok_row, 0u, 0ull, 99u, q_ok, gpu::kGStatusInvalid);
            // Invalid(1) + NonFinite(10) in both step orders -> Invalid(1).
            check_two_step(ok_row, nf_row, 99u, q_ok, 1u, q_ok, gpu::kGStatusInvalid);
            check_two_step(nf_row, ok_row, 0u, q_ok, 99u, q_ok, gpu::kGStatusInvalid);
        }

        // Combined Invalid(1) + NonFinite(10) precedence in oracle_paged_block_max (both orders).
        {
            std::vector<float> pool(2u * gpu::kPageTokens, 0.0f);
            pool[0] = gpu::t4_bits_f32(gpu::kQuietNaNBits);
            const uint32_t handles[2] = {0u, 0u};
            const uint32_t slots[2] = {0u, 0u};
            std::vector<gpu::GBlockPeak> peaks;
            const uint8_t owners_nf_then_inv[2] = {0u, 3u};
            CHECK(gpu::oracle_paged_block_max(pool.data(), 2u, handles, owners_nf_then_inv, slots,
                                              1u, 512u, 2u, 0u, 2u,
                                              peaks) == gpu::kGStatusInvalid);
            const uint8_t owners_inv_then_nf[2] = {3u, 0u};
            CHECK(gpu::oracle_paged_block_max(pool.data(), 2u, handles, owners_inv_then_nf, slots,
                                              1u, 512u, 2u, 0u, 2u,
                                              peaks) == gpu::kGStatusInvalid);
        }

        // Sharp-peak FP32 & BF16 oracle invariants (peak=30.0, 12.0, 1e7, bg=-10.0, temp=0.6).
        {
            const float inv_t_sharp = spec_inv_temp(0.6f);
            const std::array<uint32_t, 4> peak_ids = {0u, gpu::rank_vocab_start(1u),
                                                      gpu::rank_vocab_start(2u),
                                                      gpu::kVocabTotal - 1u};
            const std::array<float, 4> peak_vals = {30.0f, 12.0f, 1e7f, 30.0f};
            for (bool use_bf16 : {false, true}) {
                std::vector<gpu::SoftmaxPartial> sp(size_t(3) * 4u);
                gpu::SoaProposal24Bits chs{};
                std::array<uint64_t, 4> ubs{};
                std::array<uint32_t, 4> ptids{};
                for (uint32_t row = 0u; row < 4u; ++row) {
                    std::vector<float> row_logits(gpu::kVocabTotal, -10.0f);
                    row_logits[peak_ids[row]] = peak_vals[row];
                    if (use_bf16) {
                        for (uint32_t i = 0u; i < gpu::kVocabTotal; ++i) {
                            row_logits[i] = gpu::t4_bf16_to_f32(gpu::f32_to_bf16_rne(row_logits[i]));
                        }
                    }
                    ptids[row] = peak_ids[row];
                    chs.ids[row] = peak_ids[row];
                    chs.q_bits[row] = std::bit_cast<uint64_t>(0.5);
                    ubs[row] = std::bit_cast<uint64_t>(0.25);
                    for (uint32_t r = 0u; r < 3u; ++r) {
                        const uint32_t vs = gpu::rank_vocab_start(r);
                        const uint32_t vl = gpu::rank_vocab_len(r);
                        const float *rp = row_logits.data() + vs;
                        sp[size_t(r) * 4u + row] = gpu::oracle_sharded_softmax_partial_f32(
                            [&](uint32_t i) { return rp[i]; }, vs, vl, ptids[row], inv_t_sharp);
                    }
                }
                CHECK(gpu::oracle_sharded_softmax_reduce3(sp.data(), 1u, 4u, &chs, 1u, ubs.data(),
                                                          ptids.data(), r_out,
                                                          s_out) == gpu::kGStatusOk);
                CHECK(s_out[0].status == gpu::kGStatusOk && s_out[0].accepted_count == 4u);
                for (uint32_t row = 0u; row < 4u; ++row) {
                    CHECK(r_out[row].status == gpu::kGStatusOk);
                    CHECK(r_out[row].global_sum_exp >= 1.0f);
                    CHECK(r_out[row].p_exact >= 0.0f && r_out[row].p_exact <= 1.0f);
                    CHECK(std::fabs(r_out[row].p_exact - 1.0f) <= 1e-5f);
                }
            }
        }

        std::printf("[PASS] GPU spec validators & CPU oracles (max |p_f32-p_f64|=%.3e, "
                    "phase1=%.2f MiB, phase2=%.2f MiB, limit=240.00 MiB)\n",
                    max_f64_diff,
                    static_cast<double>(gpu::kBudgetPhase1TotalBytes) / (1024.0 * 1024.0),
                    static_cast<double>(gpu::kBudgetPhase2TotalBytes) / (1024.0 * 1024.0));
    }
}

} // namespace

int main() {
    test_fixed_ratios_and_no_dynamic_waterfill();
    test_page_lifecycle_cow_inflight_poison();
    test_g_gather_parity_matrix();
    test_soa_and_verifier_v2();
    test_stage1_hardening_fixes();
    test_gpu_spec_bit_helpers_and_bf16();
    test_gpu_spec_validators_and_oracles();
    std::printf("ALL track4-obl-gpu host tests PASSED (%d checks)\n", g_checks);
    return 0;
}
