// d119_plan_agree_host_test.cpp -- production-bound host test for the D119 fix.
//
// Build:
//   sh d119_extract_prod.sh <patched-candidate-root> <build-dir>
//   g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off
//       -I <patched-candidate-root>/runtime/src -I <build-dir>
//       d119_plan_agree_host_test.cpp -o d119_plan_agree_host_test
//
// The test compiles:
//   - d119_prod_types.inc / d119_prod_funcs.inc: exact production
//     dspine2_agree_error_and_payload and fabric_preflight_mode bodies,
//     TailStepPlan/StepAgree layout, enum values and inline limit.
//   - dspine2_tail_live.hpp directly from the patched candidate tree.
// It supplies only the transport/peer mock and a minimal Engine shape needed by
// those exact function bodies. No HIP, RDMA, service, network or device access.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "dspine2_tail_live.hpp"
#include "d119_prod_types.inc"

struct hm_rdma_engine {};
struct hm_rdma_inline_exchange_t {
    uint8_t local[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t peer[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t length = 0;
};
static_assert(sizeof(hm_rdma_inline_exchange_t) ==
                  HM_RDMA_INLINE_MAX_BYTES * (1u + HM_RDMA_LINKS) + sizeof(uint32_t),
              "inline exchange mock layout");

struct MockNet {
    std::array<std::vector<uint8_t>, HM_RDMA_WORLD_SIZE> msgs{};
    std::array<uint64_t, HM_RDMA_WORLD_SIZE> calls{};
    int link_peer[HM_RDMA_WORLD_SIZE][HM_RDMA_LINKS] = {};
    bool fail_transport = false;
    hm_engine_status_t fail_status = HM_ENGINE_E_RDMA;
};

struct Engine {
    struct Fabric {
        bool connected = false;
        int peer_link[HM_RDMA_WORLD_SIZE] = {-1, -1, -1};
    } fabric;
    struct Cfg {
        uint32_t rank = 0;
    } cfg;
    struct W {
        struct Opt {
            bool on = false;
            explicit operator bool() const { return on; }
        } dfly{}, dspine2{};
        std::unordered_map<std::string, unsigned> tensors;
    } w;
    bool engram_allgather_embed = false;
    MockNet *net = nullptr;
};

// The mock transport validates the exact length/bytes the helper puts on the wire
// and places each peer's message on the link mapped to that peer. Mismatched
// lengths model the production mailbox readiness check: no rank completes.
hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t) {
    if (!e.net) return HM_ENGINE_E_RDMA;
    MockNet &net = *e.net;
    ++net.calls[e.cfg.rank];
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (net.msgs[r].size() != ex.length) return HM_ENGINE_E_RDMA;
    }
    if (net.fail_transport) return net.fail_status;
    const auto &mine = net.msgs[e.cfg.rank];
    if (mine.size() != ex.length || std::memcmp(mine.data(), ex.local, ex.length) != 0)
        return HM_ENGINE_E_PROTOCOL;
    for (uint32_t link = 0; link < HM_RDMA_LINKS; ++link) {
        const int peer = net.link_peer[e.cfg.rank][link];
        if (peer < 0 || peer >= int(HM_RDMA_WORLD_SIZE) || peer == int(e.cfg.rank))
            return HM_ENGINE_E_PROTOCOL;
        std::memset(ex.peer[link], 0, sizeof(ex.peer[link]));
        std::memcpy(ex.peer[link], net.msgs[peer].data(), ex.length);
    }
    return HM_ENGINE_OK;
}

#include "d119_prod_funcs.inc"

namespace {

int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string &what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

using Tk = std::array<uint8_t, kDspine2Slots>;
using Toks = std::array<uint32_t, kDspine2Slots>;
using Statuses = std::array<hm_engine_status_t, HM_RDMA_WORLD_SIZE>;
using Agrees = std::array<StepAgree, HM_RDMA_WORLD_SIZE>;

StepAgree make_agree(uint32_t bs, const Tk &tk, uint32_t mask, const Toks &toks) {
    StepAgree a{};
    a.plan.bs = bs;
    std::memcpy(a.plan.target_k, tk.data(), tk.size());
    a.active_mask = mask;
    std::memcpy(a.toks, toks.data(), sizeof(a.toks));
    return a;
}

std::vector<uint8_t> wire(uint32_t status, const StepAgree &agree) {
    std::vector<uint8_t> out(sizeof(uint32_t) + sizeof(StepAgree));
    std::memcpy(out.data(), &status, sizeof(status));
    std::memcpy(out.data() + sizeof(status), &agree, sizeof(agree));
    return out;
}

void bind_links(Engine &e, MockNet &net, uint32_t rank, bool reversed) {
    int link = 0;
    for (uint32_t peer = 0; peer < HM_RDMA_WORLD_SIZE; ++peer) {
        if (peer == rank) continue;
        const int slot = reversed ? (int(HM_RDMA_LINKS) - 1 - link) : link;
        e.fabric.peer_link[peer] = slot;
        net.link_peer[rank][slot] = int(peer);
        ++link;
    }
}

struct RunResult {
    Statuses status{};
    Agrees agreed{};
    std::array<uint64_t, HM_RDMA_WORLD_SIZE> calls{};
    uint64_t total_calls = 0;
};

RunResult run_agree(const Statuses &sts, const Agrees &agrees, uint32_t owner_rank,
                    uint32_t plan_bytes = sizeof(TailStepPlan), bool reversed = false,
                    bool disconnected = false, bool fail_transport = false,
                    hm_engine_status_t fail_status = HM_ENGINE_E_RDMA,
                    bool corrupt_owner_link = false) {
    MockNet net;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
        net.msgs[r] = wire(uint32_t(sts[r]), agrees[r]);
    net.fail_transport = fail_transport;
    net.fail_status = fail_status;
    RunResult out;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        Engine e;
        e.cfg.rank = r;
        e.fabric.connected = !disconnected;
        bind_links(e, net, r, reversed);
        if (corrupt_owner_link && r != owner_rank) e.fabric.peer_link[owner_rank] = -1;
        e.net = &net;
        StepAgree got{};
        out.status[r] = dspine2_agree_error_and_payload(
            e, sts[r], &agrees[r], sizeof(StepAgree), &got, owner_rank, plan_bytes);
        out.agreed[r] = got;
    }
    out.calls = net.calls;
    for (auto c : net.calls) out.total_calls += c;
    return out;
}

bool all_status(const RunResult &r, hm_engine_status_t want) {
    return r.status[0] == want && r.status[1] == want && r.status[2] == want;
}
bool all_calls_once(const RunResult &r) {
    return r.calls[0] == 1u && r.calls[1] == 1u && r.calls[2] == 1u && r.total_calls == 3u;
}
bool all_agreed_equal(const RunResult &r, const StepAgree &want) {
    for (const auto &a : r.agreed)
        if (std::memcmp(&a, &want, sizeof(want)) != 0) return false;
    return true;
}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
hm_engine_status_t old_owner_only_result(uint32_t rank, uint32_t owner_rank,
                                         const std::array<uint32_t, 3> &digests,
                                         const Statuses &sts) {
    Statuses sorted = sts;
    std::sort(sorted.begin(), sorted.end());
    for (auto s : sorted)
        if (s != HM_ENGINE_OK) return s;
    return digests[owner_rank] == digests[rank] ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
}

void test_layout_and_preconditions() {
    check(sizeof(TailStepPlan) == sizeof(uint32_t) + kDspine2Slots,
          "layout: TailStepPlan is uint32 bs + 16 target_k bytes");
    check(sizeof(StepAgree) == sizeof(TailStepPlan) + sizeof(uint32_t) +
                                   sizeof(uint32_t) * kDspine2Slots,
          "layout: StepAgree is plan + active_mask + 16 tokens, no padding");
    check(sizeof(uint32_t) + sizeof(StepAgree) == 92u,
          "wire: status + StepAgree is 92 bytes");
    check(sizeof(uint32_t) + sizeof(StepAgree) <= HM_RDMA_INLINE_MAX_BYTES,
          "wire: status + StepAgree fits 96-byte inline");

    Tk tk = {8, 3, 2, 5, 1, 4, 2, 6, 0, 0, 0, 0, 0, 0, 0, 0};
    Toks toks{};
    for (uint32_t i = 0; i < kDspine2Slots; ++i) toks[i] = 100u + i;
    Agrees ag;
    for (uint32_t r = 0; r < 3; ++r) ag[r] = make_agree(8, tk, 0x5u << r, toks);
    Statuses ok = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
    {
        auto r = run_agree(ok, ag, 0, sizeof(TailStepPlan), false, false, false, HM_ENGINE_E_RDMA);
        check(all_status(r, HM_ENGINE_OK), "accepted path returns OK");
        check(all_calls_once(r), "accepted path performs exactly one inline exchange per rank");
        check(all_agreed_equal(r, ag[0]), "accepted path adopts the owner payload");
    }
    {
        auto r = run_agree(ok, ag, 0, sizeof(StepAgree) + 1u);
        check(all_status(r, HM_ENGINE_E_INVALID),
              "precondition: plan_bytes > payload_bytes is rejected");
    }
    {
        // 4-byte status + 93-byte payload exceeds the 96-byte inline limit.
        std::array<uint8_t, 93> big{};
        for (uint32_t r = 0; r < 3; ++r) {
            Engine e;
            e.cfg.rank = r;
            e.fabric.connected = true;
            MockNet net;
            net.msgs[r].assign(97, 0);
            e.net = &net;
            std::array<uint8_t, 93> out{};
            auto st = dspine2_agree_error_and_payload(e, HM_ENGINE_OK, big.data(),
                                                      uint32_t(big.size()), out.data(), 0u, 0u);
            check(st == HM_ENGINE_E_INVALID && net.calls[r] == 0,
                  "precondition: 97-byte inline message rejected before exchange");
        }
    }
    {
        Engine e;
        e.cfg.rank = 0;
        e.fabric.connected = true;
        MockNet net;
        e.net = &net;
        StepAgree out{};
        check(dspine2_agree_error_and_payload(e, HM_ENGINE_OK, &ag[0], sizeof(ag[0]),
                                              &out, 3u, sizeof(TailStepPlan)) == HM_ENGINE_E_INVALID,
              "precondition: owner_rank >= world size rejected");
        check(dspine2_agree_error_and_payload(e, HM_ENGINE_OK, nullptr, sizeof(ag[0]),
                                              &out, 0u, 0u) == HM_ENGINE_E_INVALID,
              "precondition: null local payload rejected");
        check(dspine2_agree_error_and_payload(e, HM_ENGINE_OK, &ag[0], sizeof(ag[0]),
                                              nullptr, 0u, 0u) == HM_ENGINE_E_INVALID,
              "precondition: null owner payload rejected");
    }
    {
        auto r = run_agree(ok, ag, 1, sizeof(TailStepPlan), false, false, false, HM_ENGINE_E_RDMA,
                           true);
        check(r.status[1] == HM_ENGINE_OK, "owner rank does not need peer_link[owner]");
        check(r.status[0] == HM_ENGINE_E_PROTOCOL && r.status[2] == HM_ENGINE_E_PROTOCOL,
              "non-owner invalid owner link rejected after status/plan checks");
    }
}

void test_owner_decisions_and_peer_order() {
    Tk tk = {8, 3, 2, 5, 1, 4, 2, 6, 0, 0, 0, 0, 0, 0, 0, 0};
    Toks toks0{}, toks1{}, toks2{};
    for (uint32_t i = 0; i < kDspine2Slots; ++i) {
        toks0[i] = 100u + i;
        toks1[i] = 200u + i;
        toks2[i] = 300u + i;
    }
    Agrees ag;
    ag[0] = make_agree(8, tk, 0x01u, toks0);
    ag[1] = make_agree(8, tk, 0x02u, toks1);
    ag[2] = make_agree(8, tk, 0x04u, toks2);
    Statuses ok = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
    for (bool reversed : {false, true}) {
        for (uint32_t owner = 0; owner < 3; ++owner) {
            auto r = run_agree(ok, ag, owner, sizeof(TailStepPlan), reversed);
            check(all_status(r, HM_ENGINE_OK) && all_calls_once(r),
                  "peer order/owner: accepted path returns OK with one exchange");
            check(all_agreed_equal(r, ag[owner]),
                  "peer order/owner: all ranks adopt owner mask and tokens even when locals differ");
        }
    }
    // plan_bytes == 0 preserves pass-1 owner-only agreement semantics.
    {
        auto r = run_agree(ok, ag, 1, 0);
        check(all_status(r, HM_ENGINE_OK) && all_agreed_equal(r, ag[1]),
              "pass-1 mode (plan_bytes=0) still adopts owner payload only");
    }
    // Earlier pass-1 decision: local prefix lengths can differ, and rank 0 owns
    // the 16-byte target_k adopted by every rank before the tail plan is formed.
    {
        const std::array<Tk, 3> local_k = {{
            {8, 3, 2, 5, 1, 4, 2, 6, 0, 0, 0, 0, 0, 0, 0, 0},
            {7, 2, 2, 4, 1, 4, 2, 5, 0, 0, 0, 0, 0, 0, 0, 0},
            {6, 2, 1, 4, 1, 3, 2, 5, 0, 0, 0, 0, 0, 0, 0, 0},
        }};
        for (bool reversed : {false, true}) {
            MockNet net;
            for (uint32_t r = 0; r < 3; ++r) {
                net.msgs[r].resize(sizeof(uint32_t) + sizeof(Tk));
                uint32_t zero = uint32_t(HM_ENGINE_OK);
                std::memcpy(net.msgs[r].data(), &zero, sizeof(zero));
                std::memcpy(net.msgs[r].data() + sizeof(zero), local_k[r].data(), sizeof(Tk));
            }
            std::array<Tk, 3> got{};
            std::array<hm_engine_status_t, 3> sts{};
            for (uint32_t r = 0; r < 3; ++r) {
                Engine e;
                e.cfg.rank = r;
                e.fabric.connected = true;
                bind_links(e, net, r, reversed);
                e.net = &net;
                sts[r] = dspine2_agree_error_and_payload(
                    e, HM_ENGINE_OK, local_k[r].data(), uint32_t(sizeof(Tk)),
                    got[r].data(), 0u, 0u);
            }
            for (uint32_t r = 0; r < 3; ++r) {
                check(sts[r] == HM_ENGINE_OK && got[r] == local_k[0] &&
                          net.calls[r] == 1u,
                      "pass-1 owner adoption: all ranks copy rank 0 target_k, one exchange");
            }
        }
    }
}

void test_mismatches_all_ranks_owners_orders() {
    Tk base_tk = {8, 3, 2, 5, 1, 4, 2, 6, 0, 0, 0, 0, 0, 0, 0, 0};
    Toks toks{};
    for (uint32_t i = 0; i < kDspine2Slots; ++i) toks[i] = 500u + i;
    Statuses ok = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};

    uint32_t mismatch_cases = 0;
    for (uint32_t owner = 0; owner < 3; ++owner) {
        for (uint32_t changed_rank = 0; changed_rank < 3; ++changed_rank) {
            for (bool reversed : {false, true}) {
                // bs mismatch on every rank, including non-owner pairs when
                // changed_rank != owner and the remaining peer matches the owner.
                Agrees ag;
                for (uint32_t r = 0; r < 3; ++r)
                    ag[r] = make_agree(8, base_tk, 0x00u, toks);
                ag[changed_rank].plan.bs = 7u;
                auto r = run_agree(ok, ag, owner, sizeof(TailStepPlan), reversed);
                check(all_status(r, HM_ENGINE_E_PROTOCOL),
                      "bs mismatch: every rank rejects symmetrically");
                check(all_calls_once(r), "bs mismatch: one exchange per rank");
                ++mismatch_cases;

                // Exact 16-byte target_k: every slot, including bytes beyond bs.
                for (uint32_t slot = 0; slot < kDspine2Slots; ++slot) {
                    Agrees slot_ag;
                    for (uint32_t rr = 0; rr < 3; ++rr)
                        slot_ag[rr] = make_agree(8, base_tk, 0x00u, toks);
                    slot_ag[changed_rank].plan.target_k[slot] ^= 0x01u;
                    auto sr = run_agree(ok, slot_ag, owner, sizeof(TailStepPlan), reversed);
                    check(all_status(sr, HM_ENGINE_E_PROTOCOL),
                          "target_k slot mismatch: every rank rejects symmetrically");
                    check(all_calls_once(sr),
                          "target_k slot mismatch: one exchange per rank");
                    ++mismatch_cases;
                }
            }
        }
    }
    std::printf("mismatch matrix: %u rank/owner/order/slot cases\n", mismatch_cases);

    // Explicit non-owner pair with owner matching one peer: the old owner-only
    // comparison lets owner and matching peer proceed while the third exits.
    {
        Agrees ag;
        for (uint32_t r = 0; r < 3; ++r)
            ag[r] = make_agree(8, base_tk, 0x00u, toks);
        ag[2].plan.target_k[3] ^= 0x02u;  // owner 0 and rank 1 agree; rank 2 differs
        std::array<uint32_t, 3> digests = {0x11111111u, 0x11111111u, 0x22222222u};
        uint32_t old_ok = 0;
        for (uint32_t r = 0; r < 3; ++r)
            old_ok += old_owner_only_result(r, 0u, digests, ok) == HM_ENGINE_OK;
        check(old_ok == 2u,
              "negative control: old owner-only comparison lets 2 peers proceed / 1 exit");
        auto r = run_agree(ok, ag, 0u, sizeof(TailStepPlan));
        check(all_status(r, HM_ENGINE_E_PROTOCOL),
              "non-owner pair mismatch: new all-peer comparison rejects all 3");
        check(r.status[0] == r.status[1] && r.status[1] == r.status[2],
              "non-owner pair mismatch: failure is symmetric");
    }
    // All three ranks disagree (no pair can proceed), across owner/peer order.
    {
        Agrees ag;
        for (uint32_t r = 0; r < 3; ++r) {
            Tk tk = base_tk;
            tk[r] ^= uint8_t(1u << r);
            ag[r] = make_agree(8, tk, 0x00u, toks);
        }
        for (bool reversed : {false, true}) {
            for (uint32_t owner = 0; owner < 3; ++owner) {
                auto r = run_agree(ok, ag, owner, sizeof(TailStepPlan), reversed);
                check(all_status(r, HM_ENGINE_E_PROTOCOL) && all_calls_once(r),
                      "all-distinct plan mismatch rejects every rank symmetrically");
            }
        }
    }
    // Accepted path across every bs value and varied 16-byte target_k.
    for (uint32_t bs = 1; bs <= kDspine2Slots; ++bs) {
        Tk tk{};
        for (uint32_t b = 0; b < kDspine2Slots; ++b)
            tk[b] = uint8_t(1u + ((b + bs) % 7u));
        Agrees ag;
        for (uint32_t r = 0; r < 3; ++r) ag[r] = make_agree(bs, tk, 0x00u, toks);
        auto r = run_agree(ok, ag, bs % 3u, sizeof(TailStepPlan), (bs & 1u) != 0u);
        check(all_status(r, HM_ENGINE_OK) && all_calls_once(r) &&
                  all_agreed_equal(r, ag[bs % 3u]),
              "accepted path: all bs 1..16 carry exact plan and adopt owner");
    }
}

void test_error_ordering_and_transport_branches() {
    Tk base_tk = {8, 3, 2, 5, 1, 4, 2, 6, 0, 0, 0, 0, 0, 0, 0, 0};
    Toks toks{};
    Agrees ag;
    for (uint32_t r = 0; r < 3; ++r) ag[r] = make_agree(8, base_tk, 0x00u, toks);
    ag[1].plan.target_k[2] ^= 0x04u;  // plan mismatch must not preempt status error

    struct Case {
        const char *name;
        Statuses sts;
        hm_engine_status_t want;
    };
    const Case cases[] = {
        {"all OK + plan mismatch -> E_PROTOCOL", {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK},
         HM_ENGINE_E_PROTOCOL},
        {"E_CAPACITY on rank 0 overrides plan mismatch",
         {HM_ENGINE_E_CAPACITY, HM_ENGINE_OK, HM_ENGINE_OK}, HM_ENGINE_E_CAPACITY},
        {"E_HIP on rank 1 overrides E_PROTOCOL on rank 2",
         {HM_ENGINE_OK, HM_ENGINE_E_HIP, HM_ENGINE_E_PROTOCOL}, HM_ENGINE_E_HIP},
        {"E_CAPACITY (7) wins over E_PROTOCOL (9)",
         {HM_ENGINE_E_PROTOCOL, HM_ENGINE_E_CAPACITY, HM_ENGINE_OK}, HM_ENGINE_E_CAPACITY},
    };
    for (const auto &c : cases) {
        for (bool reversed : {false, true}) {
            for (uint32_t owner = 0; owner < 3; ++owner) {
                auto r = run_agree(c.sts, ag, owner, sizeof(TailStepPlan), reversed);
                check(all_status(r, c.want),
                      std::string("error ordering: ") + c.name);
                check(all_calls_once(r), "error ordering: one exchange per rank");
            }
        }
    }
    // Status failure on each individual rank reaches every rank identically.
    for (uint32_t failing = 0; failing < 3; ++failing) {
        for (hm_engine_status_t code : {HM_ENGINE_E_HIP, HM_ENGINE_E_CAPACITY}) {
            Statuses sts = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
            sts[failing] = code;
            for (bool reversed : {false, true}) {
                for (uint32_t owner = 0; owner < 3; ++owner) {
                    auto r = run_agree(sts, ag, owner, sizeof(TailStepPlan), reversed);
                    check(all_status(r, code) && all_calls_once(r),
                          "single-rank error propagates symmetrically to all ranks");
                }
            }
        }
    }
    {
        Statuses ok = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        for (bool reversed : {false, true}) {
            auto r = run_agree(ok, ag, 0, sizeof(TailStepPlan), reversed, false, true,
                               HM_ENGINE_E_RDMA);
            check(all_status(r, HM_ENGINE_E_RDMA) && all_calls_once(r),
                  "transport failure propagates symmetrically");
        }
    }
    {
        // Disconnected path preserves local status and performs no exchange.
        Statuses sts = {HM_ENGINE_OK, HM_ENGINE_E_HIP, HM_ENGINE_E_PROTOCOL};
        auto r = run_agree(sts, ag, 2, sizeof(TailStepPlan), false, true);
        for (uint32_t rr = 0; rr < 3; ++rr)
            check(r.status[rr] == sts[rr] && r.calls[rr] == 0,
                  "disconnected path: local status, zero exchange");
    }
}

void test_plan_mapping_binding() {
    // Include the production header's plan builders and check dense row mapping
    // for every bs 1..16 and every live step of varied target_k vectors.
    namespace dt = hmrt::dspine2_tail;
    check(dt::kSlots == kDspine2Slots, "plan header kSlots == production kDspine2Slots");
    check(dt::kInlineMax == HM_RDMA_INLINE_MAX_BYTES,
          "plan header kInlineMax == production inline limit");
    for (uint32_t bs = 1; bs <= kDspine2Slots; ++bs) {
        Tk tk{};
        uint32_t max_k = 0;
        for (uint32_t b = 0; b < bs; ++b) {
            tk[b] = uint8_t(1u + ((b * 3u + bs) % 7u));
            max_k = std::max<uint32_t>(max_k, tk[b]);
        }
        for (uint32_t j = 1; j < max_k; ++j) {
            const uint32_t mask = dt::target_mask(bs, j, tk.data());
            const dt::RowPlan p = dt::make_plan(bs, mask);
            uint32_t expected = 0;
            for (uint32_t b = 0; b < bs; ++b)
                if (j < tk[b]) ++expected;
            check(p.count == expected, "slot map: plan count matches live target_k slots");
            uint32_t seen = 0;
            uint32_t previous = 0;
            for (uint32_t b = 0; b < bs; ++b) {
                if (j < tk[b]) {
                    check(seen < p.count && p.row[seen] == b,
                          "slot map: rows are canonical batch indices in ascending order");
                    check(previous < b || seen == 0,
                          "slot map: dense visit order is strictly ascending");
                    check(p.dense[b] == seen && p.row[p.dense[b]] == b,
                          "slot map: dense[b] round-trips to row[dense[b]] == b");
                    check(((b << 26) & 0x0000ffffu) == 0u && ((b << 26) >> 30) == 0u,
                          "slot map: dense row fits the 4-bit entry row field [26,30)");
                    previous = b;
                    ++seen;
                } else {
                    check(p.dense[b] == UINT32_MAX,
                          "slot map: dead batch row has no dense mapping");
                }
            }
            check(seen == p.count, "slot map: all dense rows enumerated once");
        }
        const dt::RowPlan full = dt::make_plan(bs, dt::full_mask(bs));
        check(full.count == bs, "slot map: full mask is identity over bs rows");
    }
    // Negative control for an omitted compact_cand/live_rows flag: identical
    // (bs, target_k) can still produce different collective m if one rank builds
    // live rows and another keeps the full-bs plan.
    {
        const Tk ragged = {8, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0};
        const dt::RowPlan live = dt::make_plan(8, dt::target_mask(8, 1, ragged.data()));
        const dt::RowPlan full = dt::make_plan(8, dt::full_mask(8));
        check(live.count == 1u && full.count == 8u && live.count != full.count,
              "negative control: compact_cand/live_rows mismatch changes m despite equal plan fields");
    }
}

void test_preflight_and_mixed_binaries() {
    Engine e;
    const uint32_t base_mode = fabric_preflight_mode(e);
    check((base_mode & (1u << 6)) != 0u,
          "preflight: production fabric_preflight_mode sets distinct bit 6");
    check((base_mode & ((1u << 4) | (1u << 5))) == 0u,
          "preflight: bit 6 is distinct from low feature bits 0..5");
    check(((base_mode >> 16) & 0xffffu) == 7u,
          "preflight: stage rev bits unchanged");
    const uint32_t prior_mode = base_mode & ~(1u << 6);
    check(prior_mode != base_mode, "preflight: prior binary mode lacks bit 6");
    e.w.dspine2.on = true;
    check((fabric_preflight_mode(e) & (1u << 6)) != 0u,
          "preflight: bit 6 remains set for other feature combinations");
    e.w.dfly.on = true;
    e.engram_allgather_embed = true;
    e.w.tensors["vision.patch_embed.proj.weight"] = 1u;
    const uint32_t flags_mode = fabric_preflight_mode(e);
    check((flags_mode & (1u << 6)) != 0u && (flags_mode & 0xfu) == 0xfu,
          "preflight: bit 6 independent of low feature flags");
    const uint32_t prior_flags_mode = flags_mode & ~(1u << 6);

    // The production preflight loop rejects a rank if any peer's mode differs.
    auto preflight_vote = [](uint32_t rank, const std::array<uint32_t, 3> &modes) {
        for (uint32_t p = 0; p < 3; ++p)
            if (p != rank && modes[p] != modes[rank]) return HM_ENGINE_E_PROTOCOL;
        return HM_ENGINE_OK;
    };
    for (uint32_t bits = 0; bits < 8u; ++bits) {
        std::array<uint32_t, 3> modes{};
        for (uint32_t r = 0; r < 3; ++r)
            modes[r] = (bits & (1u << r)) ? flags_mode : prior_flags_mode;
        const bool mixed = bits != 0u && bits != 7u;
        for (uint32_t r = 0; r < 3; ++r) {
            const auto st = preflight_vote(r, modes);
            check(mixed ? st == HM_ENGINE_E_PROTOCOL : st == HM_ENGINE_OK,
                  "preflight: mixed prior/new binaries fail; homogeneous succeeds");
        }
    }

    // Wire-length check: new 92-byte record vs prior 76-byte record. The
    // production mailbox readiness requires exact length equality with every peer.
    struct OldStepAgree {
        uint32_t active_mask;
        uint32_t plan_digest;
        uint32_t toks[kDspine2Slots];
    };
    static_assert(sizeof(OldStepAgree) == 72u, "prior Y09 StepAgree layout");
    const uint32_t new_len = uint32_t(sizeof(uint32_t) + sizeof(StepAgree));
    const uint32_t old_len = uint32_t(sizeof(uint32_t) + sizeof(OldStepAgree));
    check(new_len == 92u && old_len == 76u && new_len != old_len,
          "mixed binaries: new and prior inline wire lengths differ");
    for (uint32_t bits = 0; bits < 8u; ++bits) {
        std::array<uint32_t, 3> lens{};
        for (uint32_t r = 0; r < 3; ++r)
            lens[r] = (bits & (1u << r)) ? new_len : old_len;
        const bool mixed = bits != 0u && bits != 7u;
        for (uint32_t r = 0; r < 3; ++r) {
            bool ready = true;
            for (uint32_t p = 0; p < 3; ++p)
                if (p != r && lens[p] != lens[r]) ready = false;
            check(mixed ? !ready : ready,
                  "mixed binaries: exact mailbox length blocks mixed collectives");
        }
    }
}

}  // namespace

int main() {
    test_layout_and_preconditions();
    test_owner_decisions_and_peer_order();
    test_mismatches_all_ranks_owners_orders();
    test_error_ordering_and_transport_branches();
    test_plan_mapping_binding();
    test_preflight_and_mixed_binaries();
    std::printf("d119 host test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
