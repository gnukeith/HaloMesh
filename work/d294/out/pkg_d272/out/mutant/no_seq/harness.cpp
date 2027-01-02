// D272 synthetic harness: executes the real extracted inline_pick_batch and the
// real extracted transport inline-state helpers. No production source is edited.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>

#include "halomesh_engine.h"
#include "halomesh_transport.h"
#include "decision_capture.hpp"
#include "rank_evidence_adapter.hpp"

namespace hmrt {
constexpr int kVocab = 129280;
constexpr uint32_t kPickBytes = sizeof(float) + sizeof(uint16_t);
constexpr uint32_t kInlinePicks = HM_RDMA_INLINE_MAX_BYTES / kPickBytes;

void split32_extents(int dim, int out[3]);

struct Fabric {
    hm_rdma_engine_t *rdma = nullptr;
    bool connected = false;
    uint32_t node_id = 0;
    int peer_link[3] = {-1, -1, -1};
};
struct Engine {
    Fabric fabric;
    struct {
        uint32_t rank = 0;
    } cfg;
};

hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex,
                                   uint64_t timeout_ns);

#include "out/extracted_math.inc"
#include "out/extracted_pick.inc"
} // namespace hmrt

#include "out/extracted_transport_masks.inc"
extern "C" {
#include "out/extracted_transport_tag.inc"
#include "out/extracted_transport_inline.inc"
}

using hmrt::Engine;
using hmrt::kInlinePicks;
using hmrt::kPickBytes;
using hmrt::kVocab;

// ---------------------------------------------------------------------------
// Fake transport used to exercise the real inline_pick_batch.
// ---------------------------------------------------------------------------
struct FakeTransport {
    std::function<hm_engine_status_t(Engine &, hm_rdma_inline_exchange_t &, uint32_t)> handler;
    hmrt::dec_cap::synthetic::RankEvidenceLog log;
    uint32_t calls = 0;
    uint64_t next_seq = 0;
    void reset() {
        handler = nullptr;
        log.clear();
        calls = 0;
        next_seq = 0;
    }
};

static FakeTransport *g_fake = nullptr;

namespace hmrt {
hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex,
                                   uint64_t timeout_ns) {
    (void)timeout_ns;
    if (!g_fake || !g_fake->handler) return HM_ENGINE_E_RDMA;
    const uint32_t call = g_fake->calls++;
    return g_fake->handler(e, ex, call);
}
} // namespace hmrt

struct PickVal {
    float score = 0.0f;
    uint16_t local = 0;
};

static void encode_pick(uint8_t *dst, PickVal v) {
    std::memcpy(dst, &v.score, sizeof(float));
    dst[4] = uint8_t(v.local & 0xffu);
    dst[5] = uint8_t(v.local >> 8);
}

static int rank_for_link(const Engine &e, int link) {
    for (int r = 0; r < 3; ++r) {
        if (e.fabric.peer_link[r] == link) return r;
    }
    return -1;
}

static uint32_t score_bits_of(const hmrt::dec_cap::PickTrace &t, uint32_t r) {
    return t.score_bits[r];
}

static void emit_fake_row(const char *name, uint32_t row, hm_engine_status_t inline_st,
                          hm_engine_status_t adapter_st,
                          const hmrt::dec_cap::PickTrace &tr,
                          const hmrt::dec_cap::PickTrace &pre, uint32_t chosen,
                          const FakeTransport &ft) {
    std::printf("{\"suite\":\"fake\",\"case\":\"%s\",\"row\":%u,\"inline_status\":%d,"
                "\"adapter_status\":%d,\"ranks_present\":%u,\"winner\":%u,"
                "\"winner_rank\":%u,\"pre_ranks_present\":%u,\"pre_winner\":%u,"
                "\"pre_winner_rank\":%u,\"pre_tok0\":%u,\"pre_tok1\":%u,"
                "\"pre_tok2\":%u,\"chosen\":%u,\"tok0\":%u,\"tok1\":%u,\"tok2\":%u,"
                "\"score0_bits\":%u,\"score1_bits\":%u,\"score2_bits\":%u,"
                "\"evidence_count\":%u,\"calls\":%u}\n",
                name, row, int(inline_st), int(adapter_st), unsigned(tr.ranks_present),
                tr.winner, unsigned(tr.winner_rank), unsigned(pre.ranks_present),
                pre.winner, unsigned(pre.winner_rank), pre.tok[0], pre.tok[1], pre.tok[2],
                chosen, tr.tok[0], tr.tok[1], tr.tok[2], score_bits_of(tr, 0),
                score_bits_of(tr, 1), score_bits_of(tr, 2), ft.log.count, ft.calls);
}

struct Case {
    const char *name;
    uint32_t me = 0;
    int peer_link[3] = {-1, -1, -1};
    uint32_t count = 1;
    std::array<float, 33> local_scores{};
    std::array<uint32_t, 33> local_tokens{};
    std::array<std::array<PickVal, 33>, 3> peer{};
};

static void init_trace(hmrt::dec_cap::PickTrace *tr, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        tr[i] = hmrt::dec_cap::PickTrace{};
        for (uint32_t r = 0; r < 3; ++r) tr[i].tok[r] = 0xDEADBEEFu;
        tr[i].winner = 0xDEADBEEFu;
        tr[i].winner_rank = 0xAAu;
        tr[i].ranks_present = 0x5Au;
    }
}

static void setup_engine(Engine &e, const Case &c) {
    static int dummy_engine_storage = 0;
    e = Engine{};
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&dummy_engine_storage);
    e.fabric.connected = true;
    e.cfg.rank = c.me;
    for (int r = 0; r < 3; ++r) e.fabric.peer_link[r] = c.peer_link[r];
}

static hm_engine_status_t conforming_write(Engine &e, hm_rdma_inline_exchange_t &ex,
                                           const Case &c, uint32_t call,
                                           FakeTransport &ft, uint8_t peer_rank_override,
                                           uint32_t written_override) {
    const uint32_t n = ex.length / kPickBytes;
    const uint32_t row_off = call * kInlinePicks;
    hmrt::dec_cap::synthetic::ExchangeEvidence ev;
    ev.seq = ft.next_seq;
    ev.expected_bytes = ex.length;
    ev.fresh = true;
    for (uint32_t link = 0; link < HM_RDMA_LINKS; ++link) {
        int r = rank_for_link(e, int(link));
        if (peer_rank_override != 0xffu) r = int(peer_rank_override);
        if (r < 0) r = 0;
        const uint32_t ncopy = written_override == 0xffffffffu ? ex.length : written_override;
        uint8_t tmp[HM_RDMA_INLINE_MAX_BYTES]{};
        for (uint32_t i = 0; i < n && i < 16u; ++i) {
            encode_pick(tmp + i * kPickBytes, c.peer[uint32_t(r)][row_off + i]);
        }
        if (ncopy > HM_RDMA_INLINE_MAX_BYTES) return HM_ENGINE_E_PROTOCOL;
        std::memcpy(ex.peer[link], tmp, ncopy);
        ev.written_bytes[link] = ncopy;
        ev.peer_rank[link] = uint8_t(r);
    }
    ft.log.record(ev);
    ++ft.next_seq;
    return HM_ENGINE_OK;
}

static void run_case(const Case &c,
                     std::function<hm_engine_status_t(Engine &, hm_rdma_inline_exchange_t &,
                                                      uint32_t, FakeTransport &)>
                         handler,
                     uint32_t expected_rows_to_emit) {
    Engine e;
    setup_engine(e, c);
    FakeTransport ft;
    ft.reset();
    g_fake = &ft;
    ft.handler = [&c, handler, &ft](Engine &eng, hm_rdma_inline_exchange_t &ex,
                                    uint32_t call) -> hm_engine_status_t {
        return handler(eng, ex, call, ft);
    };
    std::array<float, 33> scores = c.local_scores;
    std::array<uint32_t, 33> tokens = c.local_tokens;
    std::array<uint32_t, 33> chosen{};
    for (auto &v : chosen) v = 0xDEADBEEFu;
    std::array<hmrt::dec_cap::PickTrace, 33> trace;
    init_trace(trace.data(), c.count);
    hm_engine_status_t st =
        hmrt::inline_pick_batch(e, scores.data(), tokens.data(), c.count, chosen.data(),
                                trace.data());
    const auto pre_trace = trace;
    hm_engine_status_t ast = hmrt::dec_cap::synthetic::finalize_pick_batch(
        st, ft.log, e.fabric.peer_link, c.me, c.count, kInlinePicks, trace.data());
    if (expected_rows_to_emit == 0) {
        emit_fake_row(c.name, 0, st, ast, trace[0], pre_trace[0], chosen[0], ft);
    } else {
        for (uint32_t i = 0; i < expected_rows_to_emit; ++i) {
            emit_fake_row(c.name, i, st, ast, trace[i], pre_trace[i], chosen[i], ft);
        }
    }
    g_fake = nullptr;
}

static Case make_base_case(const char *name, uint32_t me, int link_a, int link_b) {
    Case c{};
    c.name = name;
    c.me = me;
    for (int r = 0; r < 3; ++r) c.peer_link[r] = -1;
    c.peer_link[me] = -1;
    // Assign the two peer links in rank order (a, b) to the two non-local ranks.
    uint32_t idx = 0;
    for (uint32_t r = 0; r < 3; ++r) {
        if (r == me) continue;
        c.peer_link[r] = (idx++ == 0) ? link_a : link_b;
    }
    return c;
}

// ---------------------------------------------------------------------------
// Source-derived transport model using the extracted real inline-state helpers.
// ---------------------------------------------------------------------------
enum class TxBehavior { Full, Zero, Missing, Truncated, Extra, StaleSeq, DuplicateSeq };

struct TransportModel {
    struct Link {
        hm_rdma_inline_state_t state{};
        uint8_t mailbox[2][HM_RDMA_INLINE_MAX_BYTES]{};
    };
    Link links[HM_RDMA_LINKS];
    uint64_t next_seq = 0;
    uint32_t actual_inline = HM_RDMA_INLINE_MAX_BYTES;
    bool in_flight = false;

    void init() {
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            hm_rdma_inline_init(&links[i].state, HM_RDMA_INLINE_MAX_BYTES);
            std::memset(links[i].mailbox, 0, sizeof(links[i].mailbox));
        }
        next_seq = 0;
        in_flight = false;
    }

    hm_transport_status_t exchange(const uint8_t *local, uint32_t length,
                                   const uint8_t *payload0, const uint8_t *payload1,
                                   TxBehavior b0, TxBehavior b1,
                                   uint8_t out_peer[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES]) {
        if (!local || length == 0 || length > HM_RDMA_INLINE_MAX_BYTES)
            return HM_TRANSPORT_E_INVALID;
        if (in_flight) return HM_TRANSPORT_E_INVALID;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
            if (actual_inline < length) return HM_TRANSPORT_E_UNSUPPORTED;
        const uint64_t seq = next_seq;
        const uint32_t parity = uint32_t(seq & 1u);
        const uint16_t seq16 = uint16_t(seq & 0xffffu);
        const uint32_t tag = hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 0, 0, seq16);
        const uint8_t *payloads[2] = {payload0, payload1};
        const TxBehavior behaviors[2] = {b0, b1};
        for (uint32_t link = 0; link < HM_RDMA_LINKS; ++link) {
            uint8_t *mb = links[link].mailbox[parity];
            const TxBehavior b = behaviors[link];
            hm_transport_status_t ast = HM_TRANSPORT_OK;
            if (b == TxBehavior::Missing) {
                continue;
            } else if (b == TxBehavior::Full) {
                std::memcpy(mb, payloads[link], length);
                ast = hm_rdma_inline_accept(&links[link].state, tag, length);
            } else if (b == TxBehavior::Zero) {
                std::memset(mb, 0, length);
                ast = hm_rdma_inline_accept(&links[link].state, tag, length);
            } else if (b == TxBehavior::Truncated) {
                const uint32_t n = length > 1 ? length - 1u : 1u;
                if (length > 1) std::memcpy(mb, payloads[link], n);
                ast = hm_rdma_inline_accept(&links[link].state, tag,
                                            length > 1 ? n : 0u);
            } else if (b == TxBehavior::Extra) {
                const uint32_t n = length + kPickBytes <= HM_RDMA_INLINE_MAX_BYTES
                                       ? length + kPickBytes
                                       : HM_RDMA_INLINE_MAX_BYTES;
                std::memcpy(mb, payloads[link], n);
                ast = hm_rdma_inline_accept(&links[link].state, tag, n);
            } else if (b == TxBehavior::StaleSeq) {
                const uint16_t stale16 = uint16_t((seq == 0 ? 1u : seq - 1u) & 0xffffu);
                const uint32_t stale_tag =
                    hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 0, 0, stale16);
                std::memcpy(mb, payloads[link], length);
                ast = hm_rdma_inline_accept(&links[link].state, stale_tag, length);
            } else if (b == TxBehavior::DuplicateSeq) {
                std::memcpy(mb, payloads[link], length);
                ast = hm_rdma_inline_accept(&links[link].state, tag, length);
                if (ast == HM_TRANSPORT_OK) {
                    ast = hm_rdma_inline_accept(&links[link].state, tag, length);
                }
            }
            if (ast != HM_TRANSPORT_OK) return ast;
        }
        for (uint32_t link = 0; link < HM_RDMA_LINKS; ++link) {
            if (!hm_rdma_inline_ready(&links[link].state, seq, length))
                return HM_TRANSPORT_E_RDMA_TIMEOUT;
        }
        for (uint32_t link = 0; link < HM_RDMA_LINKS; ++link) {
            std::memset(out_peer[link], 0, HM_RDMA_INLINE_MAX_BYTES);
            std::memcpy(out_peer[link], links[link].mailbox[parity], length);
            hm_transport_status_t cst = hm_rdma_inline_consume(&links[link].state, seq);
            if (cst != HM_TRANSPORT_OK) return cst;
        }
        ++next_seq;
        return HM_TRANSPORT_OK;
    }
};

static void emit_transport(const char *name, hm_transport_status_t st, uint32_t peer0_byte0,
                           uint32_t peer1_byte0, uint32_t seq_after, uint32_t ready0,
                           uint32_t ready1) {
    std::printf("{\"suite\":\"transport\",\"case\":\"%s\",\"status\":%d,"
                "\"peer0_byte0\":%u,\"peer1_byte0\":%u,\"seq_after\":%u,"
                "\"ready0\":%u,\"ready1\":%u}\n",
                name, int(st), peer0_byte0, peer1_byte0, seq_after, ready0, ready1);
}

static void run_transport_case(const char *name, const uint8_t *p0, const uint8_t *p1,
                               TxBehavior b0, TxBehavior b1, uint32_t length,
                               bool prime = false) {
    TransportModel m;
    m.init();
    uint8_t local[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t out[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES]{};
    if (prime) {
        uint8_t tmp[HM_RDMA_INLINE_MAX_BYTES]{};
        std::memset(tmp, 0x11, sizeof(tmp));
        hm_transport_status_t pst = m.exchange(local, length, tmp, tmp, TxBehavior::Full,
                                               TxBehavior::Full, out);
        if (pst != HM_TRANSPORT_OK) {
            emit_transport(name, pst, 0, 0, uint32_t(m.next_seq), 0, 0);
            return;
        }
    }
    hm_transport_status_t st = m.exchange(local, length, p0, p1, b0, b1, out);
    const uint32_t seq = uint32_t(m.next_seq);
    const uint32_t parity = uint32_t((m.next_seq ? m.next_seq - 1u : 0u) & 1u);
    const uint32_t ready0 = hm_rdma_inline_ready(&m.links[0].state, seq, length);
    const uint32_t ready1 = hm_rdma_inline_ready(&m.links[1].state, seq, length);
    (void)parity;
    emit_transport(name, st, out[0][0], out[1][0], seq, ready0, ready1);
}

static void emit_peer_id_case(const char *name, bool ok) {
    std::printf("{\"suite\":\"peerid\",\"case\":\"%s\",\"valid\":%u}\n", name,
                ok ? 1u : 0u);
}

int main() {
    // 1) Conforming baseline at rank 0, 1, 2 (including reverse link mapping).
    {
        Case c = make_base_case("conforming_rank0", 0, 0, 1);
        c.local_scores[0] = 2.0f;
        c.local_tokens[0] = 100;
        c.peer[1][0] = {1.0f, 5};
        c.peer[2][0] = {0.5f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }
    {
        Case c = make_base_case("conforming_rank1_reverse", 1, 0, 1);
        // rank1 local token = offset1 + local(10) = 43114; peer_link[0]=1, [2]=0.
        c.peer_link[0] = 1;
        c.peer_link[2] = 0;
        c.peer_link[1] = -1;
        c.local_scores[0] = 2.0f;
        c.local_tokens[0] = 43104u + 10u;
        c.peer[0][0] = {1.0f, 5};
        c.peer[2][0] = {0.5f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }
    {
        Case c = make_base_case("conforming_rank2", 2, 0, 1);
        c.local_scores[0] = 2.0f;
        c.local_tokens[0] = 86208u + 9u;
        c.peer[0][0] = {1.0f, 5};
        c.peer[1][0] = {0.5f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }

    // 2) Legitimate zero score, valid zero id, and score -0.
    {
        Case c = make_base_case("legit_zero_score", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.0f, 5};
        c.peer[2][0] = {0.0f, 0};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }
    {
        Case c = make_base_case("legit_zero_id", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.25f, 0};
        c.peer[2][0] = {0.125f, 0};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }
    {
        Case c = make_base_case("legit_neg_zero", 0, 0, 1);
        c.local_scores[0] = -1.0f;
        c.local_tokens[0] = 5;
        c.peer[1][0] = {-0.0f, 0};
        c.peer[2][0] = {-0.0f, 0};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }

    // 3) Missing overwrites: fake returns OK without writing peer buffers.
    {
        Case c = make_base_case("missing_overwrite_fresh", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {1.0f, 5};
        c.peer[2][0] = {0.5f, 7};
        run_case(c,
                 [](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                    FakeTransport &ft) {
                     (void)e;
                     (void)call;
                     hmrt::dec_cap::synthetic::ExchangeEvidence ev;
                     ev.seq = ft.next_seq;
                     ev.expected_bytes = ex.length;
                     ev.fresh = false;
                     ft.log.record(ev);
                     return HM_ENGINE_OK;
                 },
                 1);
    }
    {
        Case c = make_base_case("missing_overwrite_one_link", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {1.0f, 5};
        c.peer[2][0] = {0.5f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     hmrt::dec_cap::synthetic::ExchangeEvidence ev;
                     ev.seq = ft.next_seq;
                     ev.expected_bytes = ex.length;
                     ev.fresh = true;
                     uint8_t tmp[HM_RDMA_INLINE_MAX_BYTES]{};
                     encode_pick(tmp, c.peer[1][0]);
                     std::memcpy(ex.peer[0], tmp, ex.length);
                     ev.written_bytes[0] = ex.length;
                     ev.peer_rank[0] = 1;
                     ev.written_bytes[1] = 0;
                     ev.peer_rank[1] = 2;
                     ft.log.record(ev);
                     ++ft.next_seq;
                     (void)e;
                     (void)call;
                     return HM_ENGINE_OK;
                 },
                 1);
    }

    // 3b) Conforming multi-chunk (count=17 -> 16 + 1) must pass with per-exchange evidence.
    {
        Case c = make_base_case("conforming_multi_chunk", 0, 0, 1);
        c.count = 17;
        for (uint32_t i = 0; i < c.count; ++i) {
            c.local_scores[i] = 1.0f + float(i) * 0.01f;
            c.local_tokens[i] = uint32_t(i + 1);
            c.peer[1][i] = {0.25f, uint16_t(100 + i)};
            c.peer[2][i] = {0.125f, uint16_t(200 + i)};
        }
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 17);
    }

    // 4) Stale exchange: second chunk returns OK without overwrite and repeats seq.
    {
        Case c = make_base_case("stale_exchange", 0, 0, 1);
        c.count = 17;
        for (uint32_t i = 0; i < c.count; ++i) {
            c.local_scores[i] = 1.0f + float(i) * 0.01f;
            c.local_tokens[i] = uint32_t(i + 1);
            c.peer[1][i] = {0.25f, uint16_t(100 + i)};
            c.peer[2][i] = {0.125f, uint16_t(200 + i)};
        }
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     if (call == 0) {
                         return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                     }
                     hmrt::dec_cap::synthetic::ExchangeEvidence ev;
                     ev.seq = ft.next_seq - 1u; // stale sequence, no increment
                     ev.expected_bytes = ex.length;
                     ev.fresh = true;
                     for (uint32_t link = 0; link < HM_RDMA_LINKS; ++link) {
                         int r = rank_for_link(e, int(link));
                         ev.written_bytes[link] = ex.length;
                         ev.peer_rank[link] = uint8_t(r < 0 ? 0 : r);
                     }
                     ft.log.record(ev);
                     return HM_ENGINE_OK; // ex.peer retains previous chunk bytes
                 },
                 17);
    }

    // 5) Duplicated ranks: both links deliver rank 1's payload.
    {
        Case c = make_base_case("duplicate_ranks", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.5f, 5};
        c.peer[2][0] = {0.25f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 1u, 0xffffffffu);
                 },
                 1);
    }
    {
        Case c = make_base_case("duplicate_peer_link", 0, 0, 0);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.5f, 5};
        c.peer[2][0] = {0.25f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }

    // 6) Incorrect count / truncated bytes.
    {
        Case c = make_base_case("truncated_bytes", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.5f, 5};
        c.peer[2][0] = {0.25f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 5u);
                 },
                 1);
    }
    {
        Case c = make_base_case("incorrect_count_partial_rows", 0, 0, 1);
        c.count = 2;
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.local_scores[1] = 1.5f;
        c.local_tokens[1] = 11;
        c.peer[1][0] = {0.5f, 5};
        c.peer[1][1] = {0.6f, 6};
        c.peer[2][0] = {0.25f, 7};
        c.peer[2][1] = {0.35f, 8};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     // ex.length is 12 (2 picks); fake writes only 6 bytes.
                     return conforming_write(e, ex, c, call, ft, 0xffu, 6u);
                 },
                 2);
    }
    {
        Case c = make_base_case("incorrect_count_extra_bytes", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.5f, 5};
        c.peer[2][0] = {0.25f, 7};
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     // ex.length is 6; fake writes 12 bytes (extra pick).
                     return conforming_write(e, ex, c, call, ft, 0xffu, 12u);
                 },
                 1);
    }

    // 7) One failed rank: invalid payload and transport error.
    {
        Case c = make_base_case("one_invalid_peer_payload", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.5f, 5};
        c.peer[2][0] = {0.25f, 60000}; // >= sizes[2] = 43072
        run_case(c,
                 [&c](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                      FakeTransport &ft) {
                     return conforming_write(e, ex, c, call, ft, 0xffu, 0xffffffffu);
                 },
                 1);
    }
    {
        Case c = make_base_case("one_transport_error", 0, 0, 1);
        c.local_scores[0] = 1.0f;
        c.local_tokens[0] = 10;
        c.peer[1][0] = {0.5f, 5};
        c.peer[2][0] = {0.25f, 7};
        run_case(c,
                 [](Engine &e, hm_rdma_inline_exchange_t &ex, uint32_t call,
                    FakeTransport &ft) {
                     (void)e;
                     (void)call;
                     hmrt::dec_cap::synthetic::ExchangeEvidence ev;
                     ev.seq = ft.next_seq;
                     ev.expected_bytes = ex.length;
                     ev.fresh = false;
                     ev.written_bytes[0] = ex.length;
                     ev.written_bytes[1] = 0;
                     ft.log.record(ev);
                     return HM_ENGINE_E_RDMA;
                 },
                 1);
    }
    {
        Case c = make_base_case("count_zero", 0, 0, 1);
        c.count = 0;
        run_case(c,
                 [](Engine &, hm_rdma_inline_exchange_t &, uint32_t, FakeTransport &) {
                     return HM_ENGINE_OK;
                 },
                 0);
    }

    // 8) Transport model using extracted real inline-state helpers.
    uint8_t p0[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t p1[HM_RDMA_INLINE_MAX_BYTES]{};
    std::memset(p0, 0x5a, sizeof(p0));
    std::memset(p1, 0xa5, sizeof(p1));
    uint8_t z0[HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t z1[HM_RDMA_INLINE_MAX_BYTES]{};
    run_transport_case("t_full", p0, p1, TxBehavior::Full, TxBehavior::Full, 6);
    run_transport_case("t_zero_payload", z0, z1, TxBehavior::Zero, TxBehavior::Zero, 6);
    run_transport_case("t_missing_link1", p0, p1, TxBehavior::Full, TxBehavior::Missing, 6);
    run_transport_case("t_truncated_link0", p0, p1, TxBehavior::Truncated,
                       TxBehavior::Full, 6);
    run_transport_case("t_extra_link0", p0, p1, TxBehavior::Extra, TxBehavior::Full, 6);
    run_transport_case("t_stale_seq_primed", p0, p1, TxBehavior::StaleSeq,
                       TxBehavior::Full, 6, true);
    run_transport_case("t_duplicate_seq", p0, p1, TxBehavior::DuplicateSeq,
                       TxBehavior::Full, 6);
    run_transport_case("t_second_consecutive", p0, p1, TxBehavior::Full, TxBehavior::Full,
                       6, true);

    // Peer identity validation mirrors rdma_fabric.cpp:2976-2980 and 3349/3418.
    auto valid_peer_ids = [](uint32_t me, uint32_t p0, uint32_t p1) {
        return !(p0 == me || p1 == me || p0 == p1 || p0 >= 3u || p1 >= 3u);
    };
    emit_peer_id_case("peerid_distinct_ok", valid_peer_ids(0, 1, 2));
    emit_peer_id_case("peerid_duplicate_rejected", valid_peer_ids(0, 1, 1));
    emit_peer_id_case("peerid_self_rejected", valid_peer_ids(0, 0, 2));

    std::printf("{\"suite\":\"summary\",\"done\":1}\n");
    return 0;
}
