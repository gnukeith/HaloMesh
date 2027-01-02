#if defined(__HIPCC__)
#include "flash_head_bf16_gfx1151.hip"
#else
#include "flash_head_bf16_spec.hpp"
#endif
#include "flash_head_rank_merge.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace flash_head;

#if defined(FLASH_HEAD_ODR_PEER)
auto peer_launcher() { return &hip_gfx1151::launch_flash_head_bf16; }
#else
namespace {
unsigned checks = 0;
#define CHECK(condition) do { \
    ++checks; \
    if (!(condition)) { \
        std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #condition); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

struct Fixture {
    uint16_t w[3]{0x3f80, 0x4000, 0x4000};
    float x = 1.0f;
    float logits[12]{};
    uint64_t keys[4]{};
    uint32_t tokens[4]{};
    float scores[4]{};
    uint32_t err{}, rows[4]{};
    HeadLaunchParams p{};

    Fixture() {
        p.w_bf16 = w;
        p.x_f32 = &x;
        p.logits_f32 = logits;
        p.partial_keys = keys;
        p.out_tokens = tokens;
        p.out_scores = scores;
        p.d_err = &err;
        p.d_row_err = rows;
        p.n_local = p.logit_stride = 3;
        p.x_num_rows = p.k_dim = p.partial_stride = p.table.num_rows = 1;
        p.table.rows[0].mode = RowMode::kFullLogits;
    }
};

void test_validation() {
    Fixture f;
    bool greedy = false;
    CHECK(validate_head_launch(f.p, greedy) == kErrNone && !greedy);
    CHECK(validate_head_launch(f.p, greedy, 32) == kErrNone);
    CHECK(validate_head_launch(f.p, greedy, 64) == kErrLaunchContract);
    CHECK(validate_head_launch(f.p, greedy, 0) == kErrLaunchContract);
#if defined(__HIPCC__)
    hipDeviceProp_t props{};
    props.warpSize = 64;
    CHECK(hip_gfx1151::launch_flash_head_bf16(f.p, nullptr, nullptr, &props) == kErrLaunchContract);
#endif
    for (bool row : {false, true}) {
        for (void *last : std::array<void *, 4>{
                 reinterpret_cast<std::byte *>(f.keys) + sizeof(f.keys) - 4,
                 f.tokens + 3, f.scores + 3, f.logits + 11}) {
            auto p = f.p;
            (row ? p.d_row_err : p.d_err) = static_cast<uint32_t *>(last);
            CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
        }
    }
    uint32_t adjacent[8]{};
    auto p = f.p;
    p.d_row_err = adjacent;
    p.out_tokens = adjacent + 3;
    CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
    p.out_tokens = adjacent + 4;
    CHECK(validate_head_launch(p, greedy) == kErrNone);
    p.d_err = adjacent + 3;
    CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
    p = f.p;
    p.partial_stride = 0;
    CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
    p = f.p;
    p.logit_stride = 2;
    CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
    p = f.p;
    p.col_off = kVocab - 2;
    CHECK(validate_head_launch(p, greedy) == kErrInvalidDim);
    p = f.p;
    p.d_err = reinterpret_cast<uint32_t *>(reinterpret_cast<std::byte *>(f.rows) + 1);
    CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
    p = f.p;
    p.out_scores = &f.x;
    CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
    p = f.p;
    p.table.rows[0].mode = RowMode::kGreedyOnly;
    p.d_err = reinterpret_cast<uint32_t *>(p.logits_f32);
    CHECK(validate_head_launch(p, greedy) == kErrLaunchContract);
    p.logits_f32 = nullptr;
    CHECK(validate_head_launch(p, greedy) == kErrNone && greedy);
    p.d_err = p.out_tokens;
    CHECK(emulate_flash_head_bf16(p) == kErrLaunchContract && f.tokens[0] == 0);
}

void test_vectors() {
    alignas(16) const float x[] = {1.25f, -0.0f, bits_to_f32(1), -42.5f, bits_to_f32(0x7fc00011)};
    for (unsigned offset : {0u, 1u}) {
        const auto v = load_f32x4(x + offset);
        CHECK(f32_to_bits(v.x) == f32_to_bits(x[offset]));
        CHECK(f32_to_bits(v.y) == f32_to_bits(x[offset + 1]));
        CHECK(f32_to_bits(v.z) == f32_to_bits(x[offset + 2]));
        CHECK(f32_to_bits(v.w) == f32_to_bits(x[offset + 3]));
    }
    alignas(16) const uint16_t w[] = {1, 0x8001, 0x7f80, 0, 0, 0xffc1, 0x3f80, 0x8000};
    const auto packed = nt_load_u128(w);
    CHECK(!bf16x2_nonfinite_bit(packed.x) && bf16x2_nonfinite_bit(packed.y));
    CHECK(bf16x2_nonfinite_bit(packed.z) && !bf16x2_nonfinite_bit(packed.w));
    alignas(16) uint16_t copy[8]{};
    store_u128(copy, packed);
    CHECK(std::equal(w, w + 8, copy));
}

constexpr float neg_inf = -std::numeric_limits<float>::infinity();
unsigned merge_cases = 0;

void check_orders(const std::array<RankArrival, 3> &picks, uint32_t status,
                  uint32_t token = kPickError, float score = neg_inf) {
    std::array<int, 3> order{0, 1, 2};
    unsigned orders = 0;
    do {
        const auto winner = merge_rank_picks({picks[order[0]], picks[order[1]], picks[order[2]]});
        CHECK(winner.status == status && winner.token == token &&
              f32_to_bits(winner.score) == f32_to_bits(score));
        ++orders;
    } while (std::next_permutation(order.begin(), order.end()));
    CHECK(orders == 6);
    ++merge_cases;
}

void test_merge() {
    static_assert(sizeof(WirePick) == 8 && offsetof(WirePick, local_id) == 4);
    const RankArrival a{0, {3, 87391}, kErrNone};
    const RankArrival b{1, {3, 0}, kErrNone};
    const RankArrival c{2, {3, 87359}, kErrNone};
    const RankArrival mask0{0, {neg_inf, kPickError}, kErrAllMasked};
    const RankArrival mask1{1, {neg_inf, kPickError}, kErrAllMasked};
    const RankArrival mask2{2, {neg_inf, kPickError}, kErrAllMasked};
    check_orders({a, b, c}, kErrNone, 87391, 3);
    check_orders({mask0, b, c}, kErrNone, 87392, 3);
    check_orders({mask0, mask1, c}, kErrNone, 262143, 3);
    check_orders({mask0, mask1, mask2}, kErrAllMasked);
    check_orders({a, b, RankArrival{2, {bits_to_f32(0x40400001), 65536}, 0}},
                 kErrNone, 240320, bits_to_f32(0x40400001));
    check_orders({RankArrival{0, {-0.0f, 65535}, 0}, RankArrival{1, {0, 1}, 0}, mask2},
                 kErrNone, 65535, 0);
    check_orders({mask0, RankArrival{1, {-2, 87391}, 0}, RankArrival{2, {-1, 0}, 0}},
                 kErrNone, 174784, -1);
    check_orders({mask0, RankArrival{1, {0, 0}, 0}, RankArrival{2, {bits_to_f32(1), 0}, 0}},
                 kErrNone, 174784, bits_to_f32(1));
    check_orders({a, b, RankArrival{2, {neg_inf, kPickError}, kErrNonFiniteWeight}}, kErrNonFiniteWeight);
    check_orders({a, b, RankArrival{2, {3, 0}, kErrNonFiniteInput}}, kErrNonFiniteInput);
    check_orders({a, b, RankArrival{2, {3, 0}, kErrNonFiniteWeight | kErrAllMasked}}, kErrNonFiniteWeight);
    check_orders({a, b, RankArrival{2, {3, 0}, 0x80000000u}}, kErrLaunchContract);
    check_orders({a, b, RankArrival{2, {3, 0}, kErrRowFaultPresent}}, kErrLaunchContract);
    check_orders({a, b, RankArrival{2, {3, 0}, kErrAllMasked}}, kErrLaunchContract);
    check_orders({a, b, RankArrival{2, {neg_inf, kPickError}, 0}}, kErrLaunchContract);
    check_orders({a, b, RankArrival{2, {0, kPickError}, kErrAllMasked}}, kErrLaunchContract);
    for (float bad : {neg_inf, -neg_inf, std::numeric_limits<float>::quiet_NaN()})
        check_orders({a, b, RankArrival{2, {bad, 0}, 0}}, kErrLaunchContract);
    check_orders({a, b, RankArrival{2, {1, 87360}, 0}}, kErrLaunchContract);
    check_orders({a, RankArrival{1, {1, 87392}, 0}, c}, kErrLaunchContract);
    check_orders({RankArrival{0, {1, 87392}, 0}, b, c}, kErrLaunchContract);
    check_orders({a, b, b}, kErrLaunchContract);
    check_orders({b, c}, kErrLaunchContract);
    check_orders({a, b, RankArrival{3, {1, 0}, 0}}, kErrLaunchContract);
    check_orders({a, b, make_rank_arrival(2, 174783, 1, 0, 0)}, kErrLaunchContract);
    check_orders({a, b, make_rank_arrival(2, kPickError, neg_inf, kErrAllMasked, 0)}, kErrLaunchContract);
    check_orders({a, b, make_rank_arrival(2, 262143, 4, kErrRowFaultPresent, 0)}, kErrNone, 262143, 4);
    check_orders({a, b, make_rank_arrival(2, 262143, 4, kErrNonFiniteWeight, 0)}, kErrNonFiniteWeight);
    check_orders({a, RankArrival{1, {3, 0}, kErrNonFiniteInput},
                  RankArrival{2, {3, 0}, kErrNonFiniteWeight}}, kErrNonFiniteInput | kErrNonFiniteWeight);
}

void test_finalizer_status() {
    Fixture f;
    float masks[3]{neg_inf, neg_inf, neg_inf};
    auto &p = f.p;
    p.corr_f32 = masks;
    p.corr_stride = p.n_local;
    p.corr_num_slots = 1;
    p.table.rows[0].corr_kind = CorrKind::kGrammarMaskAllowNegInf;
    CHECK(emulate_flash_head_bf16(p) == kErrRowFaultPresent && f.rows[0] == kErrAllMasked);
    const auto masked = make_rank_arrival(0, f.tokens[0], f.scores[0], f.err, f.rows[0]);
    const RankArrival winner{1, {1.0f, 65536}, 0};
    const RankArrival other{2, {-2.0f, 1}, 0};
    check_orders({masked, winner, other}, kErrNone, 152928, 1.0f);
    f.err = f.rows[0] = 0;
    f.w[0] = 0x7f80;
    CHECK((emulate_flash_head_bf16(p) & kErrNonFiniteWeight) != 0);
    CHECK(f.tokens[0] == kPickError && is_neg_inf_f32(f.scores[0]));
    const auto failed = make_rank_arrival(0, f.tokens[0], f.scores[0], f.err, f.rows[0]);
    check_orders({failed, winner, other}, kErrNonFiniteWeight | kErrNonFiniteLogit);
}

void test_numerics() {
    for (uint16_t bits : {0x0001, 0x007f, 0x8001, 0x807f, 0x0000, 0x8000}) {
        CHECK(f32_to_bits(bf16_to_f32(bits)) == uint32_t(bits) << 16);
    }
    CHECK(encode_greedy_key(-0.0f, 4) == encode_greedy_key(0.0f, 4));
    CHECK(encode_greedy_key(-0.0f, 4) > encode_greedy_key(0.0f, 5));
    for (auto mode : {LoadMode::kVec128Lds, LoadMode::kDirectU16}) {
        Fixture f;
        f.p.load_mode = mode;
        f.w[0] = 0x8001;
        f.w[1] = f.w[2] = 1;
        CHECK(emulate_flash_head_bf16(f.p) == kErrNone);
        CHECK(f32_to_bits(f.logits[0]) == 0x80010000u);
        CHECK(f.tokens[0] == 1 && f32_to_bits(f.scores[0]) == 0x00010000u);
        f.w[0] = 0x8000;
        f.w[1] = f.w[2] = 0;
        CHECK(emulate_flash_head_bf16(f.p) == kErrNone);
        CHECK(f.tokens[0] == 0 && f32_to_bits(f.scores[0]) == 0);
    }
}

void test_shards() {
    for (uint32_t n : {65535u, 65536u, 65537u, 87392u, 87360u}) {
        std::vector<uint16_t> weights(n, 0xbf80);
        weights.back() = 0x3f80;
        Fixture f;
        auto &p = f.p;
        p.out_slots_cap = 1;
        p.n_local = n;
        p.w_bf16 = weights.data();
        p.table.rows[0].mode = RowMode::kGreedyOnly;
        p.logits_f32 = nullptr;
        p.col_off = n == 87360 ? 174784 : 87392;
        for (uint32_t rpw : {1u, 2u, 4u}) {
            p.rows_per_wave = rpw;
            p.partial_stride = (n + 8 * rpw - 1) / (8 * rpw);
            std::vector<uint64_t> keys(p.partial_stride);
            p.partial_keys = keys.data();
            for (auto mode : {LoadMode::kVec128Lds, LoadMode::kDirectU16}) {
                p.load_mode = mode;
                f.tokens[0] = kPickError;
                CHECK(emulate_flash_head_bf16(p) == kErrNone);
                CHECK(f.tokens[0] == p.col_off + n - 1 && f.scores[0] == 1.0f);
                const auto pick = make_rank_arrival(n == 87360 ? 2 : 1, f.tokens[0],
                                                    f.scores[0], f.err, f.rows[0]);
                CHECK(pick.status == kErrNone && pick.pick.local_id == n - 1);
            }
        }
    }
}

} // namespace

int main() {
    test_validation();
    test_vectors();
    test_merge();
    test_finalizer_status();
    test_numerics();
    test_shards();
    std::printf("PASS %u checks, %u merge cases x 6 orders\n", checks, merge_cases);
}
#endif
