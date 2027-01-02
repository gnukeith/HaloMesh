#include "obl_tp2_page_router.hpp"
#include "obl_tp2_parking_mac.hpp"
#include "obl_tp2_verifier.hpp"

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

std::string hex_encode(const std::array<uint8_t, 32> &d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(d[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[d[i] & 0xFu];
    }
    return out;
}

void make_deterministic_kv_row(uint64_t session_id, uint32_t gid, std::vector<uint8_t> &row) {
    uint64_t x = session_id * 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(gid) + 1u);
    for (size_t i = 0; i < row.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        row[i] = static_cast<uint8_t>((x + i) & 0xFFu);
    }
}

// Compute exact single-owner pin rank for sequence length seq_len.
uint32_t pin_owner_for(const SingleOwnerPageRouter &router, const SessionBinding &b,
                       uint32_t seq_len) {
    const SessionState *st = router.session(b);
    CHECK(st != nullptr && seq_len > 0);
    const uint32_t pin_page = (seq_len - 1u) / router.config().page_tokens;
    CHECK(pin_page < st->pages.size());
    return st->pages[pin_page].owner;
}

void test_fixed_ratios_and_no_dynamic_waterfill() {
    // Verify equal-stripe matches A37 stripeCap (1089, 1088, 1088) for 3265 pages.
    {
        FixedInterleaver eq(PlacementRatio::equal_stripe());
        std::array<uint32_t, 3> cnt{0, 0, 0};
        for (uint32_t i = 0; i < 3265; ++i) {
            const uint32_t o = eq.owner_for_index(i);
            CHECK(o == (i % 3u));
            cnt[o]++;
        }
        CHECK(cnt[0] == 1089 && cnt[1] == 1088 && cnt[2] == 1088);
    }

    // Verify fixed balance-tp2 S=8 cap=110 stays ~42.8% on Rank 0 across short prefixes and full period
    // (NOT dynamic per-S water-filling's 74.7% on Rank 0!).
    {
        FixedInterleaver bal8(PlacementRatio::balance_tp2_s8_cap110());
        for (uint32_t len : {10u, 50u, 100u, 500u, 1000u, 3265u}) {
            const auto sc = bal8.schedule(len, 0);
            uint32_t r0 = 0;
            for (uint32_t o : sc) {
                if (o == 0) ++r0;
            }
            const uint32_t pct = (r0 * 100u) / len;
            CHECK(pct >= 38u && pct <= 52u);
        }
        const auto s1_sched = bal8.schedule(3265, 0);
        std::array<uint32_t, 3> cnt{0, 0, 0};
        for (uint32_t o : s1_sched) cnt[o]++;
        CHECK(cnt[0] == 1397 && cnt[1] == 934 && cnt[2] == 934);
        CHECK(cnt[0] * 1000 / 3265 == 427);
        CHECK(cnt[0] * 100 / 3265 < 45); // Negative contrast against dynamic 74.7%.

        // 8 sessions = exact A41 balance-tp2 S=8 cap=110 totals (11176 / 7472 / 7472).
        std::array<uint32_t, 3> total8{0, 0, 0};
        for (uint32_t s = 0; s < 8; ++s) {
            const auto sc = bal8.schedule(3265, static_cast<uint64_t>(s) * 3265u);
            for (uint32_t o : sc) total8[o]++;
        }
        CHECK(total8[0] == 11176 && total8[1] == 7472 && total8[2] == 7472);
    }

    // Verify fixed balance-tp2 S=16 cap=122 period matches exact A41 totals (19963 / 15996 / 16281).
    {
        FixedInterleaver bal16(PlacementRatio::balance_tp2_s16_cap122());
        const auto sched = bal16.schedule(52240, 0);
        std::array<uint32_t, 3> cnt{0, 0, 0};
        for (uint32_t o : sched) cnt[o]++;
        CHECK(cnt[0] == 19963 && cnt[1] == 15996 && cnt[2] == 16281);

        // Verify schedule(count, start) matches owner_for_index(start + i) at arbitrary phase.
        const auto slice = bal16.schedule(17, 3265);
        for (size_t i = 0; i < slice.size(); ++i) {
            CHECK(slice[i] == bal16.owner_for_index(3265 + i));
            CHECK(slice[i] == bal16.owner_for_offset(3265, i));
        }
    }

    // Verify O(1) arithmetic on huge custom weights and zero-weight edge ratios.
    {
        PlacementRatio huge{{1000000000000000ull, 2000000000000000ull, 3000000000000000ull}, "huge"};
        FixedInterleaver hi(huge);
        CHECK(hi.valid());
        const auto h_slice = hi.schedule(12, 0);
        std::array<uint32_t, 3> hc{0, 0, 0};
        for (uint32_t o : h_slice) hc[o]++;
        CHECK(hc[0] == 2 && hc[1] == 4 && hc[2] == 6);
        CHECK(hi.owner_for_offset(std::numeric_limits<uint64_t>::max(), 1) ==
              hi.owner_for_offset(std::numeric_limits<uint64_t>::max(), 1));

        // Near-limit total weights (UINT64_MAX/4 range) stay exact with 128-bit mul_div_ceil.
        const uint64_t big = (1ull << 60);
        PlacementRatio near_max{{big, big, big + 1u}, "near-max"};
        FixedInterleaver nm(near_max);
        CHECK(nm.valid());
        CHECK(nm.owner_for_index(0) == 0u);
        CHECK(nm.owner_for_index(1) == 1u);
        CHECK(nm.owner_for_index(2) == 2u);
        // 300 * 2^60 > 2^68 exercises the 128-bit upper limb in mul_div_ceil.
        CHECK(nm.owner_for_index(299) != 0u);
        CHECK(nm.owner_for_index(300) == 0u);

        FixedInterleaver only0(PlacementRatio{{5, 0, 0}, "only0"});
        for (uint64_t i = 0; i < 7; ++i) CHECK(only0.owner_for_index(i) == 0u);
        FixedInterleaver only2(PlacementRatio{{0, 0, 5}, "only2"});
        for (uint64_t i = 0; i < 7; ++i) CHECK(only2.owner_for_index(i) == 2u);
        FixedInterleaver skip0(PlacementRatio{{0, 2, 3}, "skip0"});
        const auto s0 = skip0.schedule(5, 0);
        std::array<uint32_t, 3> c0{0, 0, 0};
        for (uint32_t o : s0) c0[o]++;
        CHECK(c0[0] == 0 && c0[1] == 2 && c0[2] == 3);
    }

    // Invalid config checks fail closed.
    {
        RouterConfig bad{};
        bad.page_tokens = 130; // Not divisible by block_tokens=8.
        SingleOwnerPageRouter r;
        CHECK(SingleOwnerPageRouter::create(bad, r) == GStatus::Invalid);

        bad = {};
        bad.max_context_tokens = 0;
        CHECK(SingleOwnerPageRouter::create(bad, r) == GStatus::Invalid);

        bad = {};
        bad.rank_page_caps = {std::numeric_limits<uint32_t>::max(), 0, 0};
        bad.page_tokens = std::numeric_limits<uint32_t>::max();
        bad.block_tokens = 1;
        bad.allocate_kv_storage = false;
        CHECK(SingleOwnerPageRouter::create(bad, r) == GStatus::Invalid);
    }
    {
        PlacementRatio overflow{{std::numeric_limits<uint64_t>::max(), 1, 0}, "overflow"};
        CHECK(!overflow.valid());
    }
    std::printf("[PASS] fixed ratios & interleaving (equal-stripe, balance-tp2 S8/S16, no dynamic waterfill)\n");
}

void test_page_lifecycle_cow_inflight_poison() {
    RouterConfig cfg{};
    cfg.page_tokens = 128;
    cfg.block_tokens = 8;
    cfg.shortlist_k = 16;
    cfg.max_context_tokens = 4096;
    cfg.kv_row_bytes = kKvRowBytesG;
    cfg.rank_page_caps = {4, 4, 4};
    cfg.ratio = PlacementRatio::equal_stripe();
    cfg.allocate_kv_storage = true;

    SingleOwnerPageRouter router;
    CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
    const ModelDigest model = make_model_digest(0x42);

    SessionBinding parent{};
    CHECK(router.create_session(1001, model, 1, 130, 0, parent) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.used_pages(0) == 1 && router.used_pages(1) == 1 && router.used_pages(2) == 0);

    std::vector<uint8_t> row_a(kKvRowBytesG, 0u);
    std::vector<uint8_t> row_b(kKvRowBytesG, 0u);
    make_deterministic_kv_row(1, 129, row_a);
    make_deterministic_kv_row(2, 130, row_b);
    CHECK(router.write_token(parent, 129, 3.5f, row_a.data()) == GStatus::Ok);

    // Cross-tenant & wrong-model access fail closed; OOB global_pos returns Invalid.
    SessionBinding wrong_tenant = parent;
    wrong_tenant.tenant_id = 9999;
    float dummy_score = 0.0f;
    CHECK(router.read_score(wrong_tenant, 129, dummy_score) == GStatus::AuthMismatch);
    SessionBinding wrong_model = parent;
    wrong_model.model_digest = make_model_digest(0x99);
    CHECK(router.read_score(wrong_model, 129, dummy_score) == GStatus::AuthMismatch);
    CHECK(router.read_score(parent, 130, dummy_score) == GStatus::Invalid);
    CHECK(router.write_token(parent, 130, 1.0f, nullptr) == GStatus::Invalid);
    std::vector<uint8_t> stale_row = {0xAA};
    CHECK(router.read_kv_row(parent, 130, stale_row) == GStatus::Invalid && stale_row.empty());
    CHECK(router.session_owner_counts(wrong_tenant) == (std::array<uint32_t, 3>{0, 0, 0}));
    CHECK(router.session_owner_counts(parent) == (std::array<uint32_t, 3>{1, 1, 0}));

    // Fork shares tail page (refcount == 2). Mutation without CoW reserve must fail closed.
    SessionBinding child{};
    CHECK(router.fork_session(parent, 2, child) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.write_token(child, 129, 9.0f, row_b.data()) == GStatus::Capacity);
    CHECK(router.append_token(child, 7.0f, row_b.data()) == GStatus::Capacity);

    // Reserve CoW slot on tail owner (Rank 1), append to child, verify parent is untouched.
    CHECK(router.reserve_cow_tail(child) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.append_token(child, 7.0f, row_b.data()) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());

    float parent_s = 0.0f;
    float child_s = 0.0f;
    CHECK(router.read_score(parent, 129, parent_s) == GStatus::Ok && parent_s == 3.5f);
    CHECK(router.read_score(child, 129, child_s) == GStatus::Ok && child_s == 3.5f);
    std::vector<uint8_t> read_parent_kv, read_child_kv;
    CHECK(router.read_kv_row(parent, 129, read_parent_kv) == GStatus::Ok && read_parent_kv == row_a);
    CHECK(router.read_kv_row(child, 129, read_child_kv) == GStatus::Ok && read_child_kv == row_a);
    CHECK(router.read_kv_row(child, 130, read_child_kv) == GStatus::Ok && read_child_kv == row_b);

    // Hold an in-flight reader on parent's page 0 before releasing both sessions.
    const PageHandle h0 = router.session(parent)->pages[0];
    uint64_t reader_tok = 0;
    CHECK(router.acquire_reader(parent, h0, reader_tok) == GStatus::Ok && reader_tok != 0);
    CHECK(router.release_session(parent) == GStatus::Ok);
    SessionBinding stale_parent = parent;
    stale_parent.generation += 1;
    CHECK(router.release_session(parent) == GStatus::AuthMismatch);
    CHECK(router.release_session(child) == GStatus::Ok);
    CHECK(router.release_session(stale_parent) == GStatus::AuthMismatch);
    CHECK(router.verify_inverse_bijection());

    // Page 0 must stay pending_reclaim with live == false until the authorized reader finishes.
    const PageMeta *m0 = router.inspect_page(h0);
    CHECK(m0 != nullptr && m0->pending_reclaim && !m0->live && !m0->poisoned &&
          m0->in_flight_readers == 1);
    CHECK(router.used_pages(0) == 1);

    // Unauthorized release_reader attempts (cross-tenant, cross-session, wrong gen, bad token)
    // must ALL fail closed without decrementing in_flight_readers or reclaiming early.
    SessionBinding cross_sess = parent;
    cross_sess.session_id = child.session_id;
    CHECK(router.release_reader(wrong_tenant, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(wrong_model, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(cross_sess, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(stale_parent, h0, reader_tok) == GStatus::AuthMismatch);
    CHECK(router.release_reader(parent, h0, reader_tok + 1) == GStatus::AuthMismatch);
    CHECK(router.release_reader(parent, h0, 0) == GStatus::AuthMismatch);
    CHECK(m0->pending_reclaim && !m0->live && !m0->poisoned && m0->in_flight_readers == 1);
    CHECK(router.verify_inverse_bijection());

    // Once authorized reader finishes, page 0 is poisoned, generation bumps, and slot frees.
    CHECK(router.release_reader(parent, h0, reader_tok) == GStatus::Ok);
    CHECK(m0->poisoned && !m0->live && !m0->pending_reclaim && m0->generation == h0.generation + 1);
    CHECK(router.free_pages(0) == 4 && router.free_pages(1) == 4 && router.free_pages(2) == 4);
    CHECK(router.verify_inverse_bijection());

    // Releasing reader again with stale generation/token fails closed.
    CHECK(router.release_reader(parent, h0, reader_tok) == GStatus::Invalid);

    // Re-allocating slot 0 sees poisoned memory cleared only after explicit rewrite.
    SessionBinding third{};
    CHECK(router.create_session(1001, model, 3, 1, 0, third) == GStatus::Ok);
    const PageHandle h_new = router.session(third)->pages[0];
    CHECK(h_new.owner == h0.owner && h_new.slot == h0.slot && h_new.generation > h0.generation);
    uint64_t stale_tok = 999;
    CHECK(router.acquire_reader(third, h0, stale_tok) == GStatus::AuthMismatch && stale_tok == 0);
    CHECK(router.release_session(third) == GStatus::Ok);

    // seq_len == 0 create and append work cleanly without empty-vector dereference.
    SessionBinding zero_s{};
    CHECK(router.create_session(1001, model, 4, 0, 0, zero_s) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.append_token(zero_s, 2.0f, row_a.data()) == GStatus::Ok);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.release_session(zero_s) == GStatus::Ok);

    // CoW reserve exhaustion fails closed with zero partial mutation.
    SessionBinding s_a{}, s_b{};
    CHECK(router.create_session(1, model, 10, 10, 0, s_a) == GStatus::Ok);
    // Exhaust remaining 3 slots on Rank 0 with sessions pinned to phase 0.
    SessionBinding fill1{}, fill2{}, fill3{};
    CHECK(router.create_session(1, model, 11, 10, 0, fill1) == GStatus::Ok);
    CHECK(router.create_session(1, model, 12, 10, 0, fill2) == GStatus::Ok);
    CHECK(router.create_session(1, model, 13, 10, 0, fill3) == GStatus::Ok);
    CHECK(router.free_pages(0) == 0);
    CHECK(router.fork_session(s_a, 14, s_b) == GStatus::Ok);
    CHECK(router.reserve_cow_tail(s_b) == GStatus::Capacity);
    CHECK(router.verify_inverse_bijection());
    CHECK(router.release_session(s_b) == GStatus::Ok);
    CHECK(router.release_session(fill3) == GStatus::Ok);
    CHECK(router.release_session(fill2) == GStatus::Ok);
    CHECK(router.release_session(fill1) == GStatus::Ok);
    CHECK(router.release_session(s_a) == GStatus::Ok);

    std::printf("[PASS] page lifecycle (tenant/model auth, CoW tail reserve, in-flight reader, poison-on-reclaim)\n");
}

void run_gather_parity_case(const PlacementRatio &ratio, uint32_t sessions, uint32_t seq_len,
                            uint32_t shortlist_k, int pattern, bool check_real_528b_kv) {
    const uint32_t pages_per_sess = (seq_len + 127u) / 128u;
    const uint32_t total_pages = sessions * pages_per_sess;
    RouterConfig cfg{};
    cfg.page_tokens = 128;
    cfg.block_tokens = 8;
    cfg.shortlist_k = shortlist_k;
    cfg.max_context_tokens = std::max(seq_len, 4096u);
    cfg.kv_row_bytes = check_real_528b_kv ? kKvRowBytesG : 0u;
    cfg.allocate_kv_storage = check_real_528b_kv;
    cfg.ratio = ratio;
    cfg.rank_page_caps = {total_pages + 4u, total_pages + 4u, total_pages + 4u};

    SingleOwnerPageRouter router;
    CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
    const ModelDigest model = make_model_digest(0x11);

    std::vector<SessionBinding> bindings(sessions);
    std::vector<uint8_t> kv_row(check_real_528b_kv ? kKvRowBytesG : 0u);
    std::vector<std::vector<uint32_t>> multi_row_ids;
    std::mt19937 rng(20261230u + sessions * 97u + seq_len + static_cast<uint32_t>(pattern * 13));
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    for (uint32_t s = 0; s < sessions; ++s) {
        CHECK(router.create_session(42, model, s + 1, seq_len, static_cast<uint64_t>(s) * pages_per_sess,
                                    bindings[s]) == GStatus::Ok);
        std::vector<float> scores(seq_len, 0.0f);
        for (uint32_t i = 0; i < seq_len; ++i) {
            float sc = 0.0f;
            if (pattern == 0) {
                sc = dist(rng);
            } else if (pattern == 1) {
                // Heavy ties including exact +0.0f / -0.0f mix across ranks.
                const int bucket = static_cast<int>((i * 37u + s * 11u) % 5u);
                if (bucket == 0) sc = -0.0f;
                else if (bucket == 1) sc = 0.0f;
                else if (bucket == 2) sc = 1.5f;
                else if (bucket == 3) sc = -1.5f;
                else sc = 1.5f;
            } else {
                // Skewed hot keys: concentrate high scores exclusively on Rank 0's pages.
                const uint32_t lp = i / 128u;
                const uint32_t owner = router.session(bindings[s])->pages[lp].owner;
                sc = (owner == 0) ? (100.0f + dist(rng)) : (-50.0f + dist(rng));
            }
            scores[i] = sc;
            if (check_real_528b_kv) make_deterministic_kv_row(s + 1, i, kv_row);
            CHECK(router.write_token(bindings[s], i, sc, check_real_528b_kv ? kv_row.data() : nullptr) ==
                  GStatus::Ok);
        }

        // Build and wire-roundtrip all 3 ranks' g_index frames.
        std::array<GIndexFrame, 3> wire_frames;
        for (uint32_t r = 0; r < 3; ++r) {
            GIndexFrame raw{};
            CHECK(router.build_rank_g_index_frame(bindings[s], r, raw) == GStatus::Ok);
            std::vector<uint8_t> encoded;
            CHECK(encode_g_index_frame(raw, encoded));
            CHECK(decode_g_index_frame(encoded.data(), encoded.size(), shortlist_k, wire_frames[r]) ==
                  GStatus::Ok);
            // Confirm -0.0f was canonicalized to +0.0f (bit pattern 0x00000000u).
            for (uint32_t i = 0; i < wire_frames[r].header.valid_count; ++i) {
                if (wire_frames[r].scores[i] == 0.0f) {
                    CHECK(std::bit_cast<uint32_t>(wire_frames[r].scores[i]) == 0u);
                }
            }
        }

        const uint32_t pin_owner = pin_owner_for(router, bindings[s], seq_len);
        // Verify empty-owner flag at short contexts (L=1, L=7).
        if (seq_len <= 128u) {
            for (uint32_t r = 0; r < 3; ++r) {
                if (r != pin_owner) {
                    CHECK((wire_frames[r].header.flags & kGIndexFlagEmptyOwner) != 0);
                    CHECK(wire_frames[r].header.valid_count == 0);
                    CHECK((wire_frames[r].header.flags & kGIndexFlagOwnsPinnedBlock) == 0);
                } else {
                    CHECK((wire_frames[r].header.flags & kGIndexFlagOwnsPinnedBlock) != 0);
                }
            }
        }

        std::vector<uint32_t> dist_asc, ref_asc;
        std::vector<ScoreEntry> dist_ranked, ref_ranked;
        CHECK(merge_g_index_frames(wire_frames, seq_len, shortlist_k, pin_owner, dist_asc,
                                   &dist_ranked) == GStatus::Ok);
        CHECK(reference_replicated_g_shortlist(scores, shortlist_k, 8, ref_asc, &ref_ranked) ==
              GStatus::Ok);

        // Exact ranked (-score, +id) parity AND exact ascending attention traversal parity.
        CHECK(dist_ranked.size() == ref_ranked.size());
        for (size_t i = 0; i < ref_ranked.size(); ++i) {
            CHECK(std::bit_cast<uint32_t>(dist_ranked[i].score) ==
                  std::bit_cast<uint32_t>(ref_ranked[i].score));
            CHECK(dist_ranked[i].global_id == ref_ranked[i].global_id);
        }
        CHECK(dist_asc == ref_asc);
        for (size_t i = 1; i < dist_asc.size(); ++i) {
            CHECK(dist_asc[i] > dist_asc[i - 1]);
        }

        // Byte-for-byte gathered KV row check against reference deterministic rows.
        if (check_real_528b_kv) {
            std::vector<uint8_t> gathered;
            CHECK(router.gather_kv_rows_ordered(bindings[s], dist_asc, gathered) == GStatus::Ok);
            CHECK(gathered.size() == dist_asc.size() * kKvRowBytesG);
            for (size_t i = 0; i < dist_asc.size(); ++i) {
                make_deterministic_kv_row(s + 1, dist_asc[i], kv_row);
                CHECK(std::memcmp(gathered.data() + i * kKvRowBytesG, kv_row.data(), kKvRowBytesG) ==
                      0);
            }
        }

        // Negative check: non-owner claiming pin flag must fail closed.
        auto bad_pin = wire_frames;
        const uint32_t wrong_owner = (pin_owner + 1u) % 3u;
        bad_pin[wrong_owner].header.flags |= kGIndexFlagOwnsPinnedBlock;
        std::vector<uint32_t> tmp;
        CHECK(merge_g_index_frames(bad_pin, seq_len, shortlist_k, pin_owner, tmp) ==
              GStatus::Invalid);

        // Negative check: dirty sentinel slot past valid_count fails closed.
        if (wire_frames[0].header.valid_count < shortlist_k) {
            auto bad_sent = wire_frames;
            bad_sent[0].ids[wire_frames[0].header.valid_count] = 0u;
            CHECK(merge_g_index_frames(bad_sent, seq_len, shortlist_k, pin_owner, tmp) ==
                  GStatus::Invalid);
        }

        if (s < 4) multi_row_ids.push_back(dist_asc);
    }

    // Check deduplicated sorted union U_s across rows.
    const std::vector<uint32_t> u = build_sorted_union_ids(multi_row_ids);
    for (size_t i = 1; i < u.size(); ++i) CHECK(u[i] > u[i - 1]);
}

void test_g_gather_parity_matrix() {
    for (uint32_t s : {1u, 4u, 8u}) {
        for (uint32_t l : {1u, 7u, 2048u}) {
            run_gather_parity_case(PlacementRatio::equal_stripe(), s, l, kDefaultShortlistK, 0, true);
            run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), s, l,
                                   kDefaultShortlistK, 1, true);
            run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), s, l,
                                   kDefaultShortlistK, 2, false);
        }
    }
    // Full real context lengths 409,600 / 409,647 / 524,288 across S={1, 4, 8}.
    run_gather_parity_case(PlacementRatio::equal_stripe(), 1, 409600u, kDefaultShortlistK, 0, false);
    run_gather_parity_case(PlacementRatio::equal_stripe(), 1, 409647u, kDefaultShortlistK, 0, true);
    run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), 4, 409647u, kDefaultShortlistK, 1,
                           false);
    run_gather_parity_case(PlacementRatio::balance_tp2_s8_cap110(), 8, 409647u, kDefaultShortlistK, 2,
                           false);
    run_gather_parity_case(PlacementRatio::balance_tp2_s16_cap122(), 1, 524288u, kDefaultShortlistK, 0,
                           false);

    // Nonfinite NaN/Inf on a key outside top-K must still fail closed on ALL 3 ranks.
    {
        RouterConfig cfg{};
        cfg.shortlist_k = 4;
        cfg.max_context_tokens = 1024;
        cfg.kv_row_bytes = 0;
        cfg.allocate_kv_storage = false;
        cfg.rank_page_caps = {8, 8, 8};
        SingleOwnerPageRouter router;
        CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
        SessionBinding b{};
        CHECK(router.create_session(1, make_model_digest(0x5), 77, 384, 0, b) == GStatus::Ok);
        for (uint32_t i = 0; i < 384; ++i) {
            CHECK(router.write_token(b, i, static_cast<float>(i < 128 ? 100.0f : -10.0f), nullptr) ==
                  GStatus::Ok);
        }
        // Inject NaN on Rank 2's page (well outside top-4!).
        CHECK(router.write_token(b, 300, std::numeric_limits<float>::quiet_NaN(), nullptr) ==
              GStatus::Ok);
        std::array<GIndexFrame, 3> frames;
        CHECK(router.build_rank_g_index_frame(b, 0, frames[0]) == GStatus::Ok);
        CHECK(router.build_rank_g_index_frame(b, 1, frames[1]) == GStatus::Ok);
        CHECK(router.build_rank_g_index_frame(b, 2, frames[2]) == GStatus::NonFinite);
        CHECK(frames[2].header.status == static_cast<uint32_t>(GStatus::NonFinite));
        std::vector<uint32_t> merged;
        const uint32_t pin_owner = pin_owner_for(router, b, 384);
        CHECK(merge_g_index_frames(frames, 384, 4, pin_owner, merged) == GStatus::NonFinite);
        CHECK(merged.empty());
    }

    // Negative control: removing ascending sort violates reference attention traversal order.
    {
        std::vector<float> sc = {1.0f, 5.0f, 2.0f, 4.0f, 3.0f};
        std::vector<uint32_t> asc;
        std::vector<ScoreEntry> ranked;
        CHECK(reference_replicated_g_shortlist(sc, 5, 8, asc, &ranked) == GStatus::Ok);
        std::vector<uint32_t> desc_order;
        for (const auto &e : ranked) desc_order.push_back(e.global_id);
        CHECK(asc == (std::vector<uint32_t>{0, 1, 2, 3, 4}));
        CHECK(desc_order == (std::vector<uint32_t>{1, 3, 4, 2, 0}));
        CHECK(desc_order != asc);
    }

    std::printf("[PASS] G single-owner gather parity (S=1,4,8 x L=1,7,2048,409600,409647,524288, ties/-0.0, NaN, skew, empty-owner)\n");
}

void test_soa_288b_codec() {
    // Contrast packed SoA (288 B) against naive AoS struct (16 B * 24 = 384 B).
    struct NaiveAos {
        uint32_t id;
        double q;
    };
    static_assert(sizeof(NaiveAos) == 16);
    static_assert(sizeof(NaiveAos) * 24 == 384);
    static_assert(sizeof(SoaProposal24) == 288);
    static_assert(sizeof(ProposalFrame24) == 304);

    ProposalFrame24 src{};
    init_empty_proposal_frame(src, EngineStatus::Ok);
    src.stream_count = 8;
    src.draft_depth = 3;
    src.valid_count = 24;
    for (uint32_t i = 0; i < 24; ++i) {
        src.payload.ids[i] = i * 100u + 7u;
        src.payload.qs[i] = (static_cast<double>(i + 1u)) / 32.0;
    }

    std::array<uint8_t, sizeof(ProposalFrame24)> wire{};
    CHECK(encode_proposal_frame24(src, 262144u, wire) == EngineStatus::Ok);

    ProposalFrame24 dst{};
    CHECK(decode_proposal_frame24(wire.data(), wire.size(), 262144u, dst) == EngineStatus::Ok);
    CHECK(dst.valid_count == 24 && dst.stream_count == 8 && dst.draft_depth == 3);
    for (uint32_t i = 0; i < 24; ++i) {
        CHECK(dst.payload.ids[i] == src.payload.ids[i]);
        CHECK(std::bit_cast<uint64_t>(dst.payload.qs[i]) ==
              std::bit_cast<uint64_t>(src.payload.qs[i]));
    }

    // Corrupted frames fail closed.
    CHECK(decode_proposal_frame24(wire.data(), wire.size() - 1, 262144u, dst) ==
          EngineStatus::Protocol);
    auto bad_q = wire;
    put_f64_le(bad_q.data() + 112, 0.0); // q == 0.0
    CHECK(decode_proposal_frame24(bad_q.data(), bad_q.size(), 262144u, dst) ==
          EngineStatus::Protocol);
    put_f64_le(bad_q.data() + 112, std::numeric_limits<double>::quiet_NaN());
    CHECK(decode_proposal_frame24(bad_q.data(), bad_q.size(), 262144u, dst) ==
          EngineStatus::Protocol);
    auto bad_id = wire;
    put_u32_le(bad_id.data() + 16, 262144u); // id >= vocab_size
    CHECK(decode_proposal_frame24(bad_id.data(), bad_id.size(), 262144u, dst) ==
          EngineStatus::Protocol);
    auto bad_count = wire;
    put_u32_le(bad_count.data() + 4, 23u); // stream_count * draft_depth != valid_count
    CHECK(decode_proposal_frame24(bad_count.data(), bad_count.size(), 262144u, dst) ==
          EngineStatus::Protocol);
    auto bad_status = wire;
    put_u32_le(bad_status.data() + 0, static_cast<uint32_t>(EngineStatus::NonFinite));
    CHECK(decode_proposal_frame24(bad_status.data(), bad_status.size(), 262144u, dst) ==
          EngineStatus::NonFinite);
    auto unknown_status = wire;
    put_u32_le(unknown_status.data() + 0, 999u);
    CHECK(decode_proposal_frame24(unknown_status.data(), unknown_status.size(), 262144u, dst) ==
          EngineStatus::Protocol);

    // Partial frame checks trailing sentinel (including catching -0.0).
    ProposalFrame24 part{};
    init_empty_proposal_frame(part, EngineStatus::Ok);
    part.stream_count = 2;
    part.draft_depth = 2;
    part.valid_count = 4;
    for (uint32_t i = 0; i < 4; ++i) {
        part.payload.ids[i] = i + 1;
        part.payload.qs[i] = 0.25;
    }
    CHECK(encode_proposal_frame24(part, 100u, wire) == EngineStatus::Ok);
    CHECK(decode_proposal_frame24(wire.data(), wire.size(), 100u, dst) == EngineStatus::Ok);
    put_f64_le(wire.data() + 112 + 4 * 8, -0.0); // Dirty sentinel -0.0
    CHECK(decode_proposal_frame24(wire.data(), wire.size(), 100u, dst) == EngineStatus::Protocol);

    std::printf("[PASS] 288 B SoA proposal codec (static_asserts, round-trip, corruption rejection)\n");
}

void test_numerical_edge_cases_and_negative_controls() {
    // 1. Spellbreak A30b T=0.6f, logit=20.0f (plus 25.0f, 40.0f).
    const float inv_t = spec_inv_temp(0.6f);
    for (float peak : {20.0f, 25.0f, 40.0f}) {
        const float max_v = peak * inv_t;
        CHECK(sharded_softmax_prob(peak, inv_t, max_v, 1.0) == 1.0);
        // Negative control: double(peak) * double(inv_t) overshoots 1.0!
        const double broken = std::exp(double(peak) * double(inv_t) - double(max_v)) / 1.0;
        CHECK(broken > 1.0);
    }
    // Fail-closed softmax inputs.
    CHECK(sharded_softmax_prob(std::numeric_limits<float>::quiet_NaN(), inv_t, 10.0f, 1.0) == 0.0);
    CHECK(sharded_softmax_prob(std::numeric_limits<float>::infinity(), inv_t, 10.0f, 1.0) == 0.0);
    CHECK(sharded_softmax_prob(1e35f, 1e5f, 1e38f, 1.0) == 0.0);
    CHECK(sharded_softmax_prob(20.0f, inv_t, 33.333332f, 0.0) == 0.0);
    CHECK(sharded_softmax_prob(20.0f, 0.0f, 33.333332f, 1.0) == 0.0);

    std::vector<double> probs;
    double total = 0.0;
    CHECK(compute_softmax_row({}, inv_t, probs, total) == EngineStatus::Invalid);
    CHECK(compute_softmax_row({20.0f, -10.0f}, inv_t, probs, total) == EngineStatus::Ok);
    CHECK(probs[0] == 1.0 && probs[1] < 1e-10);
    CHECK(compute_softmax_row({1e35f, 1.0f}, 1e5f, probs, total) == EngineStatus::NonFinite);

    // Greedy argmax ascending tie-break & NaN fail-closed.
    uint32_t greedy_id = kInvalidTokenId;
    CHECK(compute_greedy_argmax({2.0f, 5.0f, 5.0f, 1.0f}, greedy_id) == EngineStatus::Ok);
    CHECK(greedy_id == 1u);
    CHECK(compute_greedy_argmax({1.0f, std::numeric_limits<float>::quiet_NaN()}, greedy_id) ==
          EngineStatus::NonFinite);

    // 2. Subnormal p == q == 2^-1074 at u = nextafter(1.0, 0.0).
    const double sub = std::numeric_limits<double>::denorm_min();
    const double u_max = std::nextafter(1.0, 0.0);
    bool accepted = false;
    CHECK(accept_token(sub, sub, u_max, accepted) == EngineStatus::Ok);
    CHECK(accepted);
    // Negative control: removing p >= q short-circuit causes u_max * sub == sub >= sub -> false reject!
    CHECK(!(u_max * sub < sub));

    // 3. p=[0.999999, 0.0], q=[1.0, 0.0] -> residual_mass == 0 -> HM_ENGINE_E_PROTOCOL.
    uint32_t corr_id = kInvalidTokenId;
    double res_mass = -1.0;
    CHECK(compute_correction_token({0.999999, 0.0}, {1.0, 0.0}, 0.5, corr_id, &res_mass) ==
          EngineStatus::Protocol);
    CHECK(res_mass == 0.0);

    // 4. 1-ULP CDF tail selects last_positive_idx, NEVER token 0!
    {
        const std::vector<double> weights = {0.0, 0.3, 0.3, 0.4, 0.0};
        // Force total slightly above actual sum to emulate 1-ULP rounding shortfall.
        const double inflated_total = std::nextafter(1.0, 2.0);
        uint32_t picked = 999u;
        CHECK(sample_unnormalized_cdf(weights, inflated_total, u_max, picked) == EngineStatus::Ok);
        CHECK(picked == 3u); // Last positive index, NOT 0 and NOT 4!
    }
    {
        const std::vector<double> tiny = {0.0, 1e-300, 1e-300};
        uint32_t picked = 999u;
        CHECK(sample_unnormalized_cdf(tiny, 2.000000000000001e-300, u_max, picked) ==
              EngineStatus::Ok);
        CHECK(picked == 2u);
    }

    // 4b. Ordinary valid softmax rows whose double sum != 1.0 by 1-2 ULPs still sample cleanly.
    {
        bool saw_non_unit_sum = false;
        for (int len = 2; len <= 64; ++len) {
            std::vector<float> logits(static_cast<size_t>(len));
            for (int i = 0; i < len; ++i) logits[static_cast<size_t>(i)] = static_cast<float>(i) * 0.13f - 1.7f;
            std::vector<double> row;
            double row_sum = 0.0;
            CHECK(compute_softmax_row(logits, spec_inv_temp(0.7f), row, row_sum) == EngineStatus::Ok);
            if (row_sum != 1.0) saw_non_unit_sum = true;
            uint32_t picked = 999u;
            CHECK(sample_unnormalized_cdf(row, row_sum, u_max, picked) == EngineStatus::Ok);
            CHECK(picked == static_cast<uint32_t>(len - 1));
        }
        CHECK(saw_non_unit_sum);
    }

    // 5. q(x) == 0, negative, >1, NaN all fail closed with HM_ENGINE_E_PROTOCOL.
    CHECK(accept_token(0.5, 0.0, 0.1, accepted) == EngineStatus::Protocol);
    CHECK(accept_token(0.5, -0.1, 0.1, accepted) == EngineStatus::Protocol);
    CHECK(accept_token(0.5, 1.1, 0.1, accepted) == EngineStatus::Protocol);
    CHECK(accept_token(0.5, std::numeric_limits<double>::quiet_NaN(), 0.1, accepted) ==
          EngineStatus::Protocol);
    CHECK(accept_token(0.5, 0.5, 1.0, accepted) == EngineStatus::Protocol);

    // 6. Negative control: unnormalized raw residual violates target marginal (A37 raw_residual_fails).
    {
        const double p_t = 0.75, q_t = 0.25;
        const double p_f = 0.25, q_f = 0.75;
        const double accept_t = std::min(1.0, p_t / q_t);
        const double accept_f = std::min(1.0, p_f / q_f);
        const double rej = q_t * (1.0 - accept_t) + q_f * (1.0 - accept_f);
        const double raw_res_t = std::max(p_t - q_t, 0.0);
        const double out_broken = q_t * accept_t + rej * raw_res_t;
        const double out_exact = q_t * accept_t + rej * (raw_res_t / rej);
        CHECK(std::fabs(out_broken - 0.5) < 1e-15 && std::fabs(out_broken - p_t) > 0.2);
        CHECK(std::fabs(out_exact - p_t) < 1e-15);
    }

    std::printf("[PASS] numerical edge cases & negative controls (T=0.6 sharp peak, 2^-1074, zero residual, 1-ULP tail, q==0)\n");
}

// Compute exact distribution of emitted token at depth j conditioned on reaching depth j,
// using the actual C++ accept_token, compute_correction_token, and sample_unnormalized_cdf.
std::vector<double> exact_step_marginal_via_verifier(const std::vector<double> &p,
                                                     const std::vector<double> &q) {
    const size_t v = p.size();
    std::vector<double> dist(v, 0.0);

    for (size_t x = 0; x < v; ++x) {
        if (q[x] <= 0.0) continue;
        // Exact acceptance threshold using real accept_token boundary probe.
        const double ratio = (p[x] >= q[x]) ? 1.0 : (p[x] / q[x]);
        // Confirm real accept_token accepts just below ratio and rejects at ratio (when < 1).
        if (ratio > 0.0) {
            bool acc_lo = false;
            CHECK(accept_token(p[x], q[x], std::nextafter(ratio, 0.0), acc_lo) == EngineStatus::Ok);
            CHECK(acc_lo);
        }
        if (ratio < 1.0) {
            bool acc_hi = true;
            CHECK(accept_token(p[x], q[x], ratio, acc_hi) == EngineStatus::Ok);
            CHECK(!acc_hi);
        }
        dist[x] += q[x] * ratio;

        const double rej_prob = q[x] * (1.0 - ratio);
        if (rej_prob > 0.0) {
            // Integrate correction CDF intervals by evaluating real compute_correction_token
            // at interval midpoints and summing exact weight widths.
            double z = 0.0;
            std::vector<double> r(v, 0.0);
            for (size_t y = 0; y < v; ++y) {
                r[y] = std::max(p[y] - q[y], 0.0);
                z += r[y];
            }
            CHECK(z > 0.0);
            double lo = 0.0;
            for (size_t y = 0; y < v; ++y) {
                if (r[y] <= 0.0) continue;
                const double width = r[y] / z;
                const double mid = lo + 0.5 * width;
                uint32_t corr_id = kInvalidTokenId;
                CHECK(compute_correction_token(p, q, mid, corr_id) == EngineStatus::Ok);
                CHECK(corr_id == static_cast<uint32_t>(y));
                dist[corr_id] += rej_prob * width;
                lo += width;
            }
        }
    }
    return dist;
}

void test_tp2_handshake_rollback_catchup_and_marginals() {
    // 1. Multi-step k=3 exact marginal invariance (< 1e-15 TV distance) at depths 0, 1, 2 + bonus.
    const std::vector<std::vector<double>> p_by_depth = {
        {0.55, 0.25, 0.15, 0.05},
        {0.10, 0.60, 0.20, 0.10},
        {0.25, 0.25, 0.40, 0.10},
        {0.05, 0.15, 0.30, 0.50}, // bonus row
    };
    const std::vector<std::vector<double>> q_by_depth = {
        {0.20, 0.50, 0.20, 0.10},
        {0.40, 0.20, 0.30, 0.10},
        {0.25, 0.25, 0.10, 0.40},
    };
    for (size_t j = 0; j < 3; ++j) {
        const auto got = exact_step_marginal_via_verifier(p_by_depth[j], q_by_depth[j]);
        double tv = 0.0;
        for (size_t x = 0; x < 4; ++x) tv += std::fabs(got[x] - p_by_depth[j][x]);
        tv *= 0.5;
        CHECK(tv < 1e-15);
    }
    // Bonus row exact CDF check.
    {
        double lo = 0.0;
        for (size_t x = 0; x < 4; ++x) {
            const double w = p_by_depth[3][x];
            uint32_t bid = kInvalidTokenId;
            CHECK(sample_unnormalized_cdf(p_by_depth[3], 1.0, lo + 0.5 * w, bid) ==
                  EngineStatus::Ok);
            CHECK(bid == static_cast<uint32_t>(x));
            lo += w;
        }
    }

    // 1b. Exact full-chain k=3 conditional marginal across all prefixes (reject at 0, 1, 2 + bonus).
    {
        // Prefix-dependent target law P(tok_0), P(tok_1 | tok_0), P(tok_2 | tok_0, tok_1), bonus.
        // V=2, k=3 -> exact joint law over all 2^4 = 16 emitted outcomes for the first emitted token
        // at each step conditioned on reaching that step, verifying the entire stopped chain law!
        auto target_p = [](const std::vector<uint32_t> &prefix) -> std::vector<double> {
            uint32_t h = 1;
            for (uint32_t t : prefix) h = h * 3u + t + 1u;
            const double p0 = 0.15 + 0.10 * static_cast<double>(h % 7u);
            return {p0, 1.0 - p0};
        };
        auto draft_q = [](const std::vector<uint32_t> &prefix) -> std::vector<double> {
            uint32_t h = 2;
            for (uint32_t t : prefix) h = h * 5u + t + 2u;
            const double q0 = 0.20 + 0.12 * static_cast<double>(h % 6u);
            return {q0, 1.0 - q0};
        };
        // Exact mass of emitting sequence seq of length <= 4 (stops at first rejection or bonus at len 4).
        // Sum marginal of next emitted token at every step t in {0, 1, 2, 3} given prefix!
        struct Branch {
            std::vector<uint32_t> emitted;
            double prob;
            bool stopped;
        };
        std::vector<Branch> branches = {{{}, 1.0, false}};
        for (int depth = 0; depth < 3; ++depth) {
            std::vector<Branch> next;
            for (const auto &br : branches) {
                if (br.stopped) {
                    next.push_back(br);
                    continue;
                }
                const auto p = target_p(br.emitted);
                const auto q = draft_q(br.emitted);
                for (uint32_t x = 0; x < 2; ++x) {
                    const double ratio = (p[x] >= q[x]) ? 1.0 : (p[x] / q[x]);
                    if (ratio > 0.0) {
                        bool acc = false;
                        // Step 2 ULPs below ratio to stay clear of 0.5-ULP mul rounding ties.
                        const double u_lo = std::nextafter(std::nextafter(ratio, 0.0), 0.0);
                        CHECK(accept_token(p[x], q[x], u_lo, acc) == EngineStatus::Ok);
                        CHECK(acc);
                    }
                    auto em_acc = br.emitted;
                    em_acc.push_back(x);
                    next.push_back({em_acc, br.prob * q[x] * ratio, false});

                    const double rej = q[x] * (1.0 - ratio);
                    if (rej > 0.0) {
                        bool acc = true;
                        const double u_hi = std::nextafter(std::nextafter(ratio, 2.0), 2.0);
                        if (u_hi < 1.0) {
                            CHECK(accept_token(p[x], q[x], u_hi, acc) == EngineStatus::Ok);
                            CHECK(!acc);
                        }
                        // Exact residual correction draw using real compute_correction_token.
                        const std::array<double, 2> r = {std::max(p[0] - q[0], 0.0),
                                                         std::max(p[1] - q[1], 0.0)};
                        const double z = r[0] + r[1];
                        CHECK(z > 0.0);
                        double lo = 0.0;
                        for (uint32_t y = 0; y < 2; ++y) {
                            if (r[y] <= 0.0) continue;
                            const double w = r[y] / z;
                            uint32_t cid = kInvalidTokenId;
                            CHECK(compute_correction_token(p, q, lo + 0.5 * w, cid) == EngineStatus::Ok);
                            CHECK(cid == y);
                            auto em_rej = br.emitted;
                            em_rej.push_back(y);
                            next.push_back({em_rej, br.prob * rej * w, true});
                            lo += w;
                        }
                    }
                }
            }
            branches = std::move(next);
            // Verify step marginal P(next_token | prefix) matches target_p(prefix) to < 1e-15 TV!
            std::vector<std::vector<uint32_t>> prefixes;
            for (const auto &br : branches) {
                if (static_cast<int>(br.emitted.size()) == depth + 1) {
                    std::vector<uint32_t> pref(br.emitted.begin(), br.emitted.end() - 1);
                    if (std::find(prefixes.begin(), prefixes.end(), pref) == prefixes.end()) {
                        prefixes.push_back(pref);
                    }
                }
            }
            for (const auto &pref : prefixes) {
                double m0 = 0.0, m1 = 0.0;
                for (const auto &br : branches) {
                    if (static_cast<int>(br.emitted.size()) == depth + 1 &&
                        std::equal(pref.begin(), pref.end(), br.emitted.begin())) {
                        if (br.emitted.back() == 0) m0 += br.prob;
                        else m1 += br.prob;
                    }
                }
                const double norm = m0 + m1;
                const auto p = target_p(pref);
                const double tv = 0.5 * (std::fabs(m0 / norm - p[0]) + std::fabs(m1 / norm - p[1]));
                CHECK(tv < 1e-15);
            }
        }
        // Bonus step (depth 3) on every surviving un-stopped full-acceptance branch.
        double bonus_mass = 0.0;
        for (const auto &br : branches) {
            if (br.stopped) continue;
            bonus_mass += br.prob;
            const auto p = target_p(br.emitted);
            double lo = 0.0;
            for (uint32_t y = 0; y < 2; ++y) {
                uint32_t bid = kInvalidTokenId;
                CHECK(sample_unnormalized_cdf(p, 1.0, lo + 0.5 * p[y], bid) == EngineStatus::Ok);
                CHECK(bid == y);
                lo += p[y];
            }
        }
        CHECK(bonus_mass > 0.0 && bonus_mass < 1.0);
    }

    // 2. Full 3-rank non-circular handshake: streams rejecting at depth 0, 1, 2 + full accept bonus!
    Rank0Verifier r0;
    Rank1ProposerHost r1;
    Rank2ProposerPeer r2;
    r0.init(4, 4);
    r1.init(4, 4);
    r2.init(4, 4);
    static_assert(Rank0Verifier::kPWeightsBytes == 0);
    static_assert(Rank0Verifier::kPKvBytes == 0);
    static_assert(Rank0Verifier::kDenseQBytes == 0);

    std::vector<Rank1StreamDraft> drafts(4);
    std::vector<StreamVerifyInputs> inputs(4);
    for (uint32_t s = 0; s < 4; ++s) {
        drafts[s].stream_id = s;
        drafts[s].draft_ids = {0u, 1u, 2u};
        drafts[s].dense_q = {q_by_depth[0], q_by_depth[1], q_by_depth[2]};
        CHECK(r2.stage_draft_ids(s, drafts[s].draft_ids) == EngineStatus::Ok);
        inputs[s].target_p_rows = {p_by_depth[0], p_by_depth[1], p_by_depth[2]};
        inputs[s].bonus_p_row = p_by_depth[3];
        inputs[s].coins.u_corr = 0.1;
        inputs[s].coins.u_bonus = 0.9; // Picks token 3 in bonus row.
    }
    // Stream 0 rejects at depth 0 (q[0]=0.2 < p[0]=0.55? Force reject at depth 0 via draft_id=1: p=0.25, q=0.50, u=0.9).
    drafts[0].draft_ids[0] = 1u;
    CHECK(r2.stage_draft_ids(0, drafts[0].draft_ids) == EngineStatus::Ok);
    inputs[0].coins.u_accept = {0.9, 0.0, 0.0};
    // Stream 1 accepts depth 0, rejects depth 1 (draft_id=0: p=0.10, q=0.40, u=0.5).
    drafts[1].draft_ids[1] = 0u;
    CHECK(r2.stage_draft_ids(1, drafts[1].draft_ids) == EngineStatus::Ok);
    inputs[1].coins.u_accept = {0.0, 0.5, 0.0};
    // Stream 2 accepts depths 0 & 1, rejects depth 2 (draft_id=3 at depth 2: p=0.10, q=0.40, u=0.5).
    drafts[2].draft_ids[2] = 3u;
    CHECK(r2.stage_draft_ids(2, drafts[2].draft_ids) == EngineStatus::Ok);
    inputs[2].coins.u_accept = {0.0, 0.0, 0.5};
    // Stream 3 accepts all 3 drafts -> receives bonus token 3!
    inputs[3].coins.u_accept = {0.0, 0.0, 0.0};

    ProposalFrame24 pframe{};
    std::array<uint8_t, sizeof(ProposalFrame24)> pwire{};
    CHECK(r1.stage_and_encode(drafts, pframe, pwire) == EngineStatus::Ok);

    CommitBroadcast commit{};
    std::vector<RejectionRequest> sent_reqs;
    std::vector<CorrectionReply> recv_replies;
    CHECK(r0.verify_round(pwire.data(), pwire.size(), inputs, r1, r2, commit, &sent_reqs,
                          &recv_replies) == EngineStatus::Ok);

    CHECK(sent_reqs.size() == 3 && recv_replies.size() == 3);
    CHECK(sent_reqs[0].stream_id == 0 && sent_reqs[0].step_j == 0);
    CHECK(sent_reqs[1].stream_id == 1 && sent_reqs[1].step_j == 1);
    CHECK(sent_reqs[2].stream_id == 2 && sent_reqs[2].step_j == 2);

    CHECK(commit.streams[0].accepted_count == 0 && commit.streams[0].rollback_len == 3);
    CHECK(commit.streams[1].accepted_count == 1 && commit.streams[1].rollback_len == 2);
    CHECK(commit.streams[2].accepted_count == 2 && commit.streams[2].rollback_len == 1);
    CHECK(commit.streams[3].accepted_count == 3 && commit.streams[3].rollback_len == 0);
    CHECK(commit.streams[3].has_emitted == 1 && commit.streams[3].emitted_token == 3u);

    // All 3 ranks agree atomically on committed token sequences.
    CHECK(r0.committed_tokens == r1.committed_tokens);
    CHECK(r0.committed_tokens == r2.committed_tokens);
    CHECK(r1.tentative.empty());

    // 3. Fail-closed correction abort: Rank 1 residual_mass == 0 aborts ALL 3 ranks atomically!
    const auto saved_r0 = r0.committed_tokens;
    const auto saved_r1 = r1.committed_tokens;
    const auto saved_r2 = r2.committed_tokens;
    std::vector<Rank1StreamDraft> bad_drafts(1);
    bad_drafts[0].stream_id = 0;
    bad_drafts[0].draft_ids = {0u};
    bad_drafts[0].dense_q = {{1.0, 0.0, 0.0, 0.0}};
    Rank0Verifier r0b;
    Rank1ProposerHost r1b;
    Rank2ProposerPeer r2b;
    r0b.init(4, 1);
    r1b.init(4, 1);
    r2b.init(4, 1);
    r0b.committed_tokens = {saved_r0[0]};
    r1b.committed_tokens = {saved_r1[0]};
    r2b.committed_tokens = {saved_r2[0]};
    CHECK(r2b.stage_draft_ids(0, bad_drafts[0].draft_ids) == EngineStatus::Ok);
    std::vector<StreamVerifyInputs> bad_in(1);
    bad_in[0].target_p_rows = {{0.999999, 0.0, 0.0, 0.0}};
    bad_in[0].bonus_p_row = {1.0, 0.0, 0.0, 0.0};
    bad_in[0].coins.u_accept = {0.9999995}; // Rejects q=1.0 > p=0.999999!
    bad_in[0].coins.u_corr = 0.5;
    CHECK(r1b.stage_and_encode(bad_drafts, pframe, pwire) == EngineStatus::Ok);
    CHECK(r0b.verify_round(pwire.data(), pwire.size(), bad_in, r1b, r2b, commit) ==
          EngineStatus::Protocol);
    CHECK(commit.status == static_cast<uint32_t>(EngineStatus::Protocol));
    CHECK(r0b.committed_tokens[0] == saved_r0[0]);
    CHECK(r1b.committed_tokens[0] == saved_r1[0]);
    CHECK(r2b.committed_tokens[0] == saved_r2[0]);
    CHECK(r1b.tentative.empty() && r2b.tentative_ids[0].empty());

    // 3b. Corrupted proposal wire aborts all 3 ranks with zero partial publication.
    {
        auto bad_wire = pwire;
        put_f64_le(bad_wire.data() + 112, 0.0); // q == 0.0
        CHECK(r1b.stage_and_encode(bad_drafts, pframe, pwire) == EngineStatus::Ok);
        CHECK(r2b.stage_draft_ids(0, bad_drafts[0].draft_ids) == EngineStatus::Ok);
        CHECK(r0b.verify_round(bad_wire.data(), bad_wire.size(), bad_in, r1b, r2b, commit) ==
              EngineStatus::Protocol);
        CHECK(r0b.committed_tokens[0] == saved_r0[0]);
        CHECK(r1b.committed_tokens[0] == saved_r1[0]);
        CHECK(r2b.committed_tokens[0] == saved_r2[0]);
        CHECK(r1b.tentative.empty() && r2b.tentative_ids[0].empty());
    }

    // 4. Exact P KV catch-up index mapping: (h_t, token_{t+1}) across multi-round boundaries.
    const std::vector<uint64_t> full_h = {100, 101, 102, 103, 104, 105, 106};
    const std::vector<uint32_t> full_toks = {10, 20, 30, 40, 50, 60, 70};
    std::vector<CatchupPair> full_ref;
    for (size_t t = 0; t + 1 < full_toks.size(); ++t) {
        full_ref.push_back(CatchupPair{static_cast<uint32_t>(t), full_h[t], full_toks[t + 1]});
    }
    // Split across 2 speculative rounds: [10, 20, 30] committed, then [40, 50, 60], boundary h_6 retained.
    std::vector<CatchupPair> round1, round2, combined;
    uint64_t boundary1 = 0, boundary2 = 0;
    CHECK(build_p_catchup_pairs(0, {full_h[0], full_h[1], full_h[2], full_h[3]},
                                {full_toks[1], full_toks[2], full_toks[3]}, round1,
                                boundary1) == EngineStatus::Ok);
    CHECK(boundary1 == full_h[3]);
    CHECK(build_p_catchup_pairs(3, {boundary1, full_h[4], full_h[5], full_h[6]},
                                {full_toks[4], full_toks[5], full_toks[6]}, round2,
                                boundary2) == EngineStatus::Ok);
    CHECK(boundary2 == full_h[6]);
    combined.insert(combined.end(), round1.begin(), round1.end());
    combined.insert(combined.end(), round2.begin(), round2.end());
    CHECK(combined == full_ref);

    std::printf("[PASS] TP2 handshake, <1e-15 marginals (k=3 depths 0,1,2 + bonus), rollback & P catch-up parity\n");
}

void test_parking_hmac_and_vectors() {
    // Official NIST FIPS 180-4 SHA-256 vectors.
    {
        const auto d_empty = Sha256::hash(nullptr, 0);
        CHECK(hex_encode(d_empty) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        const char *abc = "abc";
        const auto d_abc = Sha256::hash(reinterpret_cast<const uint8_t *>(abc), 3);
        CHECK(hex_encode(d_abc) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
    // Official RFC 4231 HMAC-SHA256 Test Case 1 & 2.
    {
        std::array<uint8_t, 20> key{};
        key.fill(0x0Bu);
        const char *data = "Hi There";
        std::array<uint8_t, 32> mac{};
        CHECK(hmac_sha256_simple(key.data(), key.size(), reinterpret_cast<const uint8_t *>(data), 8,
                                 mac));
        CHECK(hex_encode(mac) ==
              "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");

        const char *jefe = "Jefe";
        const char *what = "what do ya want for nothing?";
        CHECK(hmac_sha256_simple(reinterpret_cast<const uint8_t *>(jefe), 4,
                                 reinterpret_cast<const uint8_t *>(what), 28, mac));
        CHECK(hex_encode(mac) ==
              "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    }
    // Key > 64 B triggers RFC 2104 key hashing branch (RFC 4231 Test Case 6).
    {
        std::array<uint8_t, 131> key{};
        key.fill(0xAAu);
        const char *msg = "Test Using Larger Than Block-Size Key - Hash Key First";
        std::array<uint8_t, 32> mac{};
        CHECK(hmac_sha256_simple(key.data(), key.size(), reinterpret_cast<const uint8_t *>(msg),
                                 std::strlen(msg), mac));
        CHECK(hex_encode(mac) ==
              "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
    }

    // Parked session round-trip across Ranks 0, 1, 2.
    const std::array<uint8_t, 32> key = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    };
    const std::vector<uint8_t> payload = {0x10, 0x20, 0x30, 0x40, 0x55, 0xAA, 0xFF, 0x01};
    const ModelDigest model = make_model_digest(0x77);
    const std::array<uint32_t, 3> g_pages = {1089, 1088, 1088};
    const std::array<uint32_t, 3> p_pages = {0, 1633, 1632};

    for (uint32_t r = 0; r < 3; ++r) {
        ParkedHeader hdr{};
        hdr.rank_id = r;
        hdr.tenant_id = 4201;
        hdr.session_id = 88;
        hdr.generation = 7;
        hdr.model_hash = model;
        hdr.g_page_count = g_pages[r];
        hdr.p_page_count = p_pages[r];
        hdr.pending_token = 12345;
        hdr.rng_state = 0xCAFEBABE12345678ull;

        std::vector<uint8_t> image;
        CHECK(seal_parked_session(hdr, payload.data(), payload.size(), key.data(), key.size(),
                                  image) == EngineStatus::Ok);
        CHECK(image.size() == kParkedHeaderBytes + payload.size());

        ExpectedParkingBinding exp{4201, 88, 7, model, r, g_pages[r], p_pages[r]};
        ParkedHeader got_hdr{};
        std::vector<uint8_t> got_payload;
        CHECK(verify_parked_session(image.data(), image.size(), key.data(), key.size(), exp,
                                    got_hdr, got_payload) == EngineStatus::Ok);
        CHECK(got_payload == payload && got_hdr.pending_token == 12345 &&
              got_hdr.rng_state == 0xCAFEBABE12345678ull);

        // Tamper every possible failure axis -> all fail closed!
        auto flipped_hdr = image;
        flipped_hdr[16] ^= 0x01u;
        CHECK(verify_parked_session(flipped_hdr.data(), flipped_hdr.size(), key.data(), key.size(),
                                    exp, got_hdr, got_payload) == EngineStatus::Protocol);

        auto flipped_payload = image;
        flipped_payload.back() ^= 0x80u;
        CHECK(verify_parked_session(flipped_payload.data(), flipped_payload.size(), key.data(),
                                    key.size(), exp, got_hdr, got_payload) == EngineStatus::Protocol);

        auto flipped_mac = image;
        flipped_mac[kParkedHeaderPrefixBytes] ^= 0x01u;
        CHECK(verify_parked_session(flipped_mac.data(), flipped_mac.size(), key.data(), key.size(),
                                    exp, got_hdr, got_payload) == EngineStatus::Protocol);

        auto wrong_key = key;
        wrong_key[0] ^= 0xFFu;
        CHECK(verify_parked_session(image.data(), image.size(), wrong_key.data(), wrong_key.size(),
                                    exp, got_hdr, got_payload) == EngineStatus::Protocol);
        CHECK(verify_parked_session(image.data(), image.size(), nullptr, 0, exp, got_hdr,
                                    got_payload) == EngineStatus::Protocol);

        auto wrong_tenant = exp;
        wrong_tenant.tenant_id = 4202;
        CHECK(verify_parked_session(image.data(), image.size(), key.data(), key.size(), wrong_tenant,
                                    got_hdr, got_payload) == EngineStatus::Protocol);

        auto wrong_model = exp;
        wrong_model.model_hash = make_model_digest(0x78);
        CHECK(verify_parked_session(image.data(), image.size(), key.data(), key.size(), wrong_model,
                                    got_hdr, got_payload) == EngineStatus::Protocol);

        auto wrong_rank = exp;
        wrong_rank.rank_id = (r + 1u) % 3u;
        CHECK(verify_parked_session(image.data(), image.size(), key.data(), key.size(), wrong_rank,
                                    got_hdr, got_payload) == EngineStatus::Protocol);

        auto stale_gen = exp;
        stale_gen.generation = 8;
        CHECK(verify_parked_session(image.data(), image.size(), key.data(), key.size(), stale_gen,
                                    got_hdr, got_payload) == EngineStatus::Protocol);

        auto bad_pages = exp;
        bad_pages.g_page_count += 1;
        CHECK(verify_parked_session(image.data(), image.size(), key.data(), key.size(), bad_pages,
                                    got_hdr, got_payload) == EngineStatus::Protocol);

        // Truncated and extended buffers fail closed.
        CHECK(verify_parked_session(image.data(), image.size() - 1, key.data(), key.size(), exp,
                                    got_hdr, got_payload) == EngineStatus::Protocol);
        auto extended = image;
        extended.push_back(0u);
        CHECK(verify_parked_session(extended.data(), extended.size(), key.data(), key.size(), exp,
                                    got_hdr, got_payload) == EngineStatus::Protocol);

        // Exhaustive single-byte flip across EVERY byte (including pending_token 80..83 & rng_state 88..95).
        for (size_t i = 0; i < image.size(); ++i) {
            auto flipped = image;
            flipped[i] ^= 0x01u;
            CHECK(verify_parked_session(flipped.data(), flipped.size(), key.data(), key.size(), exp,
                                        got_hdr, got_payload) == EngineStatus::Protocol);
        }

        // Empty 0 B payload seals to exactly 136 B and rejects every single-byte flip.
        std::vector<uint8_t> empty_img;
        CHECK(seal_parked_session(hdr, nullptr, 0, key.data(), key.size(), empty_img) ==
              EngineStatus::Ok);
        CHECK(empty_img.size() == kParkedHeaderBytes);
        CHECK(verify_parked_session(empty_img.data(), empty_img.size(), key.data(), key.size(), exp,
                                    got_hdr, got_payload) == EngineStatus::Ok);
        CHECK(got_payload.empty());
        for (size_t i = 0; i < empty_img.size(); ++i) {
            auto flipped = empty_img;
            flipped[i] ^= 0x01u;
            CHECK(verify_parked_session(flipped.data(), flipped.size(), key.data(), key.size(), exp,
                                        got_hdr, got_payload) == EngineStatus::Protocol);
        }
    }

    // Sha256::final() resets cleanly for reuse; null pointer with non-zero length fails closed.
    {
        Sha256 ctx;
        const char *abc = "abc";
        CHECK(ctx.update(reinterpret_cast<const uint8_t *>(abc), 3));
        CHECK(hex_encode(ctx.final()) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        CHECK(hex_encode(ctx.final()) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        CHECK(!ctx.update(nullptr, 1));
        const std::array<uint8_t, 32> reuse_key = {1, 2, 3, 4};
        std::array<uint8_t, 32> mac{};
        CHECK(!hmac_sha256(reuse_key.data(), reuse_key.size(), nullptr, 4, nullptr, 0, nullptr, 0, mac));
    }

    std::printf("[PASS] parking HMAC-SHA256 (FIPS 180-4, RFC 4231, all-byte flips incl. pending_token/rng_state/0B, reuse)\n");
}

void test_review_regressions_v2() {
    // 1. GStatus::NonFinite aligns with HM_ENGINE_E_NONFINITE == 10.
    static_assert(static_cast<uint32_t>(GStatus::NonFinite) == 10u);
    static_assert(static_cast<uint32_t>(GStatus::NonFinite) ==
                  static_cast<uint32_t>(EngineStatus::NonFinite));

    // 2. Valid-range wire ids flip causes Protocol across all 3 ranks with zero divergence.
    {
        Rank0Verifier r0;
        Rank1ProposerHost r1;
        Rank2ProposerPeer r2;
        r0.init(2, 1);
        r1.init(2, 1);
        r2.init(2, 1);
        std::vector<Rank1StreamDraft> drafts(1);
        drafts[0].stream_id = 0;
        drafts[0].draft_ids = {0u};
        drafts[0].dense_q = {{0.5, 0.5}};
        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok);
        ProposalFrame24 pf{};
        std::array<uint8_t, sizeof(ProposalFrame24)> wire{};
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        put_u32_le(wire.data() + 16, 1u); // Flip id 0 -> 1 while q=0.5 remains valid.
        std::vector<StreamVerifyInputs> inp(1);
        inp[0].target_p_rows = {{0.5, 0.5}};
        inp[0].bonus_p_row = {1.0, 0.0};
        inp[0].coins.u_accept = {0.0};
        CommitBroadcast cb{};
        CHECK(r0.verify_round(wire.data(), wire.size(), inp, r1, r2, cb) == EngineStatus::Protocol);
        CHECK(cb.status == static_cast<uint32_t>(EngineStatus::Protocol));
        CHECK(r0.committed_tokens[0].empty() && r1.committed_tokens[0].empty() &&
              r2.committed_tokens[0].empty());
        CHECK(r1.tentative.empty() && r2.tentative_ids[0].empty() && r2.has_staged[0] == 0u);
    }

    // 3. Rank-2 desync and active_streams < max_streams atomic behavior.
    {
        // 3a. Missing stream on Rank 2 aborts all 3 ranks with zero partial commit.
        Rank0Verifier r0;
        Rank1ProposerHost r1;
        Rank2ProposerPeer r2;
        r0.init(4, 2);
        r1.init(4, 4);
        r2.init(4, 4);
        std::vector<Rank1StreamDraft> drafts(2);
        std::vector<StreamVerifyInputs> inp(2);
        for (uint32_t s = 0; s < 2; ++s) {
            drafts[s].stream_id = s;
            drafts[s].draft_ids = {s};
            drafts[s].dense_q = {{0.5, 0.5, 0.0, 0.0}};
            inp[s].target_p_rows = {{0.5, 0.5, 0.0, 0.0}};
            inp[s].bonus_p_row = {0.0, 0.0, 1.0, 0.0};
            inp[s].coins.u_accept = {0.0};
        }
        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok); // Stream 1 intentionally missing.
        ProposalFrame24 pf{};
        std::array<uint8_t, sizeof(ProposalFrame24)> wire{};
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        CommitBroadcast cb{};
        CHECK(r0.verify_round(wire.data(), wire.size(), inp, r1, r2, cb) == EngineStatus::Protocol);
        CHECK(r0.committed_tokens[0].empty() && r0.committed_tokens[1].empty());
        CHECK(r1.committed_tokens[0].empty() && r1.committed_tokens[1].empty());
        CHECK(r2.committed_tokens[0].empty() && r2.committed_tokens[1].empty());

        // 3b. Valid active_streams < max_streams (2 active of 4 allocated) commits atomically.
        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok);
        CHECK(r2.stage_draft_ids(1, {1u}) == EngineStatus::Ok);
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        CHECK(r0.verify_round(wire.data(), wire.size(), inp, r1, r2, cb) == EngineStatus::Ok);
        CHECK(r0.committed_tokens[0] == (std::vector<uint32_t>{0u, 2u}));
        CHECK(r0.committed_tokens[1] == (std::vector<uint32_t>{1u, 2u}));
        CHECK(r1.committed_tokens[0] == r0.committed_tokens[0]);
        CHECK(r1.committed_tokens[1] == r0.committed_tokens[1]);
        CHECK(r2.committed_tokens[0] == r0.committed_tokens[0]);
        CHECK(r2.committed_tokens[1] == r0.committed_tokens[1]);

        // 3c. Extra staged stream on Rank 2 (3 staged vs 2 in frame) aborts atomically.
        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok);
        CHECK(r2.stage_draft_ids(1, {1u}) == EngineStatus::Ok);
        CHECK(r2.stage_draft_ids(2, {2u}) == EngineStatus::Ok);
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        CHECK(r0.verify_round(wire.data(), wire.size(), inp, r1, r2, cb) == EngineStatus::Protocol);
        CHECK(r0.committed_tokens[0].size() == 2 && r1.committed_tokens[0].size() == 2 &&
              r2.committed_tokens[0].size() == 2);

        // 3d. Direct malformed apply_commit (partial overflow, dup stream_id, OOV emitted,
        // dirty sentinel, bad has_emitted, bad status 999) leaves committed state untouched.
        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok);
        CHECK(r2.stage_draft_ids(1, {1u}) == EngineStatus::Ok);
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        CommitStreamPlan p0{0u, 1u, {0u, kInvalidTokenId, kInvalidTokenId}, 1u, 2u, 0u};
        CommitStreamPlan p1_bad_acc{1u, 2u, {1u, 0u, kInvalidTokenId}, 0u, kInvalidTokenId, 0u};
        CommitBroadcast bad_cb{0u, {p0, p1_bad_acc}};
        CHECK(r1.validate_commit(bad_cb) == EngineStatus::Protocol);
        CHECK(r2.validate_commit(bad_cb) == EngineStatus::Protocol);
        CHECK(r1.apply_commit(bad_cb) == EngineStatus::Protocol);
        CHECK(r2.apply_commit(bad_cb) == EngineStatus::Protocol);
        CHECK(r1.committed_tokens[0].size() == 2 && r2.committed_tokens[0].size() == 2);

        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok);
        CHECK(r2.stage_draft_ids(1, {1u}) == EngineStatus::Ok);
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        CommitBroadcast dup_cb{0u, {p0, p0}};
        CHECK(r1.apply_commit(dup_cb) == EngineStatus::Protocol);
        CHECK(r2.apply_commit(dup_cb) == EngineStatus::Protocol);
        CHECK(r1.committed_tokens[0].size() == 2 && r2.committed_tokens[0].size() == 2);

        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok);
        CHECK(r2.stage_draft_ids(1, {1u}) == EngineStatus::Ok);
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        CommitStreamPlan p1_oov{1u, 1u, {1u, kInvalidTokenId, kInvalidTokenId}, 1u, 4u, 0u};
        CommitBroadcast oov_cb{0u, {p0, p1_oov}};
        CHECK(r1.apply_commit(oov_cb) == EngineStatus::Protocol);
        CHECK(r2.apply_commit(oov_cb) == EngineStatus::Protocol);
        CHECK(r1.committed_tokens[0].size() == 2 && r2.committed_tokens[0].size() == 2);

        CommitBroadcast unknown_st{999u, {}};
        CHECK(r1.apply_commit(unknown_st) == EngineStatus::Protocol);
        CHECK(r2.apply_commit(unknown_st) == EngineStatus::Protocol);

        CHECK(r2.stage_draft_ids(0, {0u}) == EngineStatus::Ok);
        CHECK(r2.stage_draft_ids(1, {1u}) == EngineStatus::Ok);
        CHECK(r1.stage_and_encode(drafts, pf, wire) == EngineStatus::Ok);
        CommitStreamPlan p1_dirty{1u, 1u, {1u, 99u, kInvalidTokenId}, 0u, kInvalidTokenId, 0u};
        CHECK(r1.validate_commit(CommitBroadcast{0u, {p0, p1_dirty}}) == EngineStatus::Protocol);
        CHECK(r2.validate_commit(CommitBroadcast{0u, {p0, p1_dirty}}) == EngineStatus::Protocol);
        CommitStreamPlan p1_flag{1u, 1u, {1u, kInvalidTokenId, kInvalidTokenId}, 2u, 0u, 0u};
        CHECK(r1.validate_commit(CommitBroadcast{0u, {p0, p1_flag}}) == EngineStatus::Protocol);
        CHECK(r2.validate_commit(CommitBroadcast{0u, {p0, p1_flag}}) == EngineStatus::Protocol);
        CHECK(r2.stage_draft_ids(0, {4u}) == EngineStatus::Protocol);
        CHECK(r2.stage_draft_ids(9, {0u}) == EngineStatus::Protocol);
        CHECK(r2.stage_draft_ids(0, {}) == EngineStatus::Protocol);
    }

    // 4. UINT32_MAX pages_for_tokens wraparound and anchor_pos overflow.
    {
        RouterConfig cfg{};
        cfg.max_context_tokens = std::numeric_limits<uint32_t>::max();
        cfg.rank_page_caps = {4, 4, 4};
        cfg.allocate_kv_storage = false;
        SingleOwnerPageRouter router;
        CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
        SessionBinding b{};
        CHECK(router.create_session(1, make_model_digest(0x3), 1,
                                    std::numeric_limits<uint32_t>::max(), 0, b) ==
              GStatus::Capacity);
        CHECK(router.verify_inverse_bijection());

        // Single-token pages near UINT32_MAX also fail cleanly with Capacity (no wrap to 0).
        cfg.page_tokens = 1;
        cfg.block_tokens = 1;
        CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
        CHECK(router.create_session(1, make_model_digest(0x3), 1,
                                    std::numeric_limits<uint32_t>::max(), 0, b) ==
              GStatus::Capacity);

        std::vector<CatchupPair> pairs;
        uint64_t btag = 0;
        CHECK(build_p_catchup_pairs(std::numeric_limits<uint32_t>::max(), {1, 2}, {10}, pairs,
                                    btag) == EngineStatus::Invalid);
        CHECK(build_p_catchup_pairs(std::numeric_limits<uint32_t>::max() - 1u, {1, 2}, {10}, pairs,
                                    btag) == EngineStatus::Ok);
        CHECK(pairs.size() == 1 && pairs[0].kv_pos == std::numeric_limits<uint32_t>::max() - 1u);
        CHECK(build_p_catchup_pairs(std::numeric_limits<uint32_t>::max() - 1u, {1, 2, 3}, {10, 20},
                                    pairs, btag) == EngineStatus::Invalid);

        // Large block_tokens in reference_replicated_g_shortlist does not wrap n_blocks.
        std::vector<uint32_t> asc;
        CHECK(reference_replicated_g_shortlist({1.0f, 2.0f}, 4,
                                               std::numeric_limits<uint32_t>::max(), asc) ==
              GStatus::Ok);
        CHECK(asc == (std::vector<uint32_t>{0u, 1u}));
    }

    // 5. merge_g_index_frames contradictory flags, unknown status 999, and LE codec error clear.
    {
        std::array<GIndexFrame, 3> frames;
        for (uint32_t r = 0; r < 3; ++r) {
            frames[r].init_empty(r, 10, 4, GStatus::Ok, kGIndexFlagEmptyOwner);
        }
        std::vector<uint32_t> out = {1u, 2u};

        // OwnsPinnedBlock | EmptyOwner with valid_count == 0 must fail closed.
        frames[0].header.flags = kGIndexFlagOwnsPinnedBlock | kGIndexFlagEmptyOwner;
        CHECK(merge_g_index_frames(frames, 10, 4, 0, out) == GStatus::Invalid);
        CHECK(out.empty());

        // OwnsPinnedBlock with valid_count == 0 (without EmptyOwner) must fail closed.
        frames[0].header.flags = kGIndexFlagOwnsPinnedBlock;
        CHECK(merge_g_index_frames(frames, 10, 4, 0, out) == GStatus::Invalid);

        // flags == 0 with valid_count == 0 must fail closed.
        frames[0].header.flags = 0u;
        CHECK(merge_g_index_frames(frames, 10, 4, 0, out) == GStatus::Invalid);

        // EmptyOwner with valid_count > 0 must fail closed.
        frames[0].header.flags = kGIndexFlagEmptyOwner;
        frames[0].header.valid_count = 1u;
        frames[0].ids[0] = 0u;
        CHECK(merge_g_index_frames(frames, 10, 4, 0, out) == GStatus::Invalid);

        // Unknown raw status 999 normalizes to GStatus::Invalid in both merge and decode.
        frames[0].init_empty(0, 10, 4, GStatus::Ok, kGIndexFlagEmptyOwner);
        frames[0].header.status = 999u;
        CHECK(merge_g_index_frames(frames, 10, 4, 0, out) == GStatus::Invalid);

        std::vector<uint8_t> enc;
        GIndexFrame valid{};
        valid.init_empty(1, 10, 2, GStatus::NonFinite, 0u);
        CHECK(encode_g_index_frame(valid, enc));
        // Verify canonical little-endian byte order explicitly (status = 10 -> 0x0A, 0x00, 0x00, 0x00).
        CHECK(enc[0] == 10u && enc[1] == 0u && enc[2] == 0u && enc[3] == 0u);
        CHECK(enc[4] == 1u && enc[5] == 0u && enc[6] == 0u && enc[7] == 0u);
        GIndexFrame decoded{};
        CHECK(decode_g_index_frame(enc.data(), enc.size(), 2, decoded) == GStatus::Ok);
        CHECK(decoded.header.status == static_cast<uint32_t>(GStatus::NonFinite));
        enc[0] = 0xE7u;
        enc[1] = 0x03u; // 999 in LE
        CHECK(decode_g_index_frame(enc.data(), enc.size(), 2, decoded) == GStatus::Invalid);
        CHECK(decoded.scores.empty() && decoded.ids.empty() && decoded.header.shortlist_k == 0u);
    }

    // 6. gather_kv_rows_ordered clears output on every error return.
    {
        RouterConfig cfg{};
        cfg.rank_page_caps = {2, 2, 2};
        SingleOwnerPageRouter router;
        CHECK(SingleOwnerPageRouter::create(cfg, router) == GStatus::Ok);
        SessionBinding b{};
        CHECK(router.create_session(1, make_model_digest(0x9), 1, 4, 0, b) == GStatus::Ok);
        std::vector<uint8_t> packed = {0xDE, 0xAD};
        CHECK(router.gather_kv_rows_ordered(b, {0u, 99u}, packed) == GStatus::Invalid);
        CHECK(packed.empty());
        packed = {0xBE, 0xEF};
        CHECK(router.gather_kv_rows_ordered(b, {1u, 1u}, packed) == GStatus::Invalid);
        CHECK(packed.empty());
        SessionBinding wrong = b;
        wrong.tenant_id = 2;
        packed = {0xCA, 0xFE};
        CHECK(router.gather_kv_rows_ordered(wrong, {0u}, packed) == GStatus::AuthMismatch);
        CHECK(packed.empty());
    }

    std::printf("[PASS] v2 review regressions (GStatus=10, wire id flip, 2-phase atomic commit, u32 overflow, g_index flags/LE/999, gather clear)\n");
}

} // namespace

int main() {
    test_fixed_ratios_and_no_dynamic_waterfill();
    test_page_lifecycle_cow_inflight_poison();
    test_g_gather_parity_matrix();
    test_soa_288b_codec();
    test_numerical_edge_cases_and_negative_controls();
    test_tp2_handshake_rollback_catchup_and_marginals();
    test_parking_hmac_and_vectors();
    test_review_regressions_v2();
    std::printf("ALL track4-obl-tp2-proto-v2 tests PASSED (%d checks)\n", g_checks);
    return 0;
}
