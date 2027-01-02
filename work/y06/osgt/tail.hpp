// tail.hpp - the native distributed greedy tail and three owner-side
// variants, driven by the same state so their outputs can be compared bit for
// bit.
//
// Source map (read-only snapshot ../reference-v8/kernels):
//   baseline  dspine2.cpp:1966-2080  (three collectives per depth)
//   V1        scoring moves to the owner; collective B disappears
//   V1b       collective A becomes an act-shard allgather; the owner
//             reproduces the three shard GEMMs and the same reduce3
//   V2        the whole tail runs at the owner; one final broadcast
//
// The oracle is always run with Mut{}, so the source semantics are never
// mutated. Only the candidate path receives the mutation under test.
#pragma once

#include "model.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace osgt {

enum Variant { V_BASELINE = 0, V1_HEAD_REPLICA = 1, V1B_ACT_GATHER = 2, V2_FULL_REPLICA = 3 };

inline const char *variant_name(int v) {
    switch (v) {
    case V_BASELINE: return "baseline";
    case V1_HEAD_REPLICA: return "V1-head-replica";
    case V1B_ACT_GATHER: return "V1b-act-gather";
    case V2_FULL_REPLICA: return "V2-full-replica";
    default: return "?";
    }
}

struct Fault {
    enum Kind { NONE = 0, ERROR_AT = 1, PERTURB_LOCAL_SCORES = 2, PERTURB_HCORR = 3 };
    Kind kind = NONE;
    uint32_t rank = 0;
    uint32_t depth = 0;
    Status code = OK;
    uint32_t rank2 = 3;  // 3 = unused
    Status code2 = OK;
};

struct TailResult {
    Status st = OK;
    Status st_by_rank[3] = {OK, OK, OK};
    std::vector<std::vector<uint32_t>> drafts;  // [rank][bs*block]
    std::vector<std::vector<uint8_t>> counts;   // [rank][bs]
    std::vector<uint32_t> masks;                // agreed active mask after each depth
    std::vector<std::vector<float>> scores;     // per depth, the owner's [bs*k_cand]
    uint64_t rounds = 0;
    uint64_t sent[3] = {0, 0, 0};
    uint64_t scored_by[3] = {0, 0, 0};   // candidate dot products per rank
    uint64_t down_macs_by[3] = {0, 0, 0};  // tail_down_proj MACs per rank
};

struct Local {
    std::vector<uint32_t> prev_tok, drafts;
    std::vector<uint8_t> count;
    std::vector<double> cum_prob, step_probs;
    uint32_t active_mask = 0;
};

// dspine2.cpp:2032-2036 - status + active mask + one token per slot. It has to
// fit the 96-byte inline exchange.
struct StepAgree {
    uint32_t status;
    uint32_t active_mask;
    uint32_t toks[16];
};
static_assert(sizeof(StepAgree) <= 96u, "agreement payload must fit the inline exchange");

inline TailResult run_tail(const TailState &s, Variant v, const std::vector<Replica> &replicas,
                           const Mut &m, const Fault &fault) {
    TailResult res;
    const Geometry &g = s.g;
    const uint32_t bs = s.bs, hidden = g.hidden, kc = g.k_cand, block = g.block;
    res.drafts.assign(3, std::vector<uint32_t>(size_t(bs) * block, 0u));
    res.counts.assign(3, std::vector<uint8_t>(bs, 0u));
    if (s.owner_rank >= 3u || !bs || bs > g.slots || s.target_k.size() != bs) {
        res.st = E_INVALID;
        return res;
    }
    if (replicas.size() != 3u) {
        res.st = E_LOAD;
        return res;
    }
    uint32_t head_rows[3], head_off[3], inter_ext[3];
    split32_extents(g.vocab, head_rows);
    split32_extents(g.tail_inter, inter_ext);
    for (int r = 0; r < 3; ++r) head_off[r] = split32_offset(g.vocab, uint32_t(r));
    for (int r = 0; r < 3; ++r)
        if (check_replica(replicas[r], s, head_rows[r], head_off[r], m) != OK) {
            res.st = E_PROTOCOL;
            return res;
        }

    std::vector<Local> loc(3);
    uint32_t eff_max = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        if (s.target_k[b] > block) {
            res.st = E_PROTOCOL;
            return res;
        }
        eff_max = std::max<uint32_t>(eff_max, s.target_k[b]);
    }
    for (int r = 0; r < 3; ++r) {
        loc[r].prev_tok = s.prev_tok;
        loc[r].drafts.assign(size_t(bs) * block, 0u);
        loc[r].count.assign(bs, 0u);
        loc[r].cum_prob.assign(bs, 1.0);
        loc[r].step_probs.assign(bs, 1.0);
        for (uint32_t b = 0; b < bs; ++b) {
            if (s.prev_tok[b] >= g.vocab) {
                res.st = E_PROTOCOL;
                return res;
            }
            loc[r].drafts[size_t(b) * block] = s.prev_tok[b];
            loc[r].count[b] = 1u;
            if (1u < s.target_k[b]) loc[r].active_mask |= (1u << b);
        }
    }

    Fabric fab;
    bool loop_started = false;
    auto finish = [&](Status st) {
        if (v == V2_FULL_REPLICA && loop_started) {
            // V2 ships the selected ids and the status exactly once, after
            // the whole tail has run at the owner.
            std::vector<uint32_t> payload;
            payload.push_back(uint32_t(st));
            payload.push_back(loc[s.owner_rank].active_mask);
            for (uint32_t b = 0; b < bs; ++b) payload.push_back(loc[s.owner_rank].count[b]);
            for (size_t i = 0; i < size_t(bs) * block; ++i)
                payload.push_back(loc[s.owner_rank].drafts[i]);
            void *dst[3] = {nullptr, nullptr, nullptr};
            fab.broadcast(payload.data(), uint32_t(payload.size() * sizeof(uint32_t)),
                          s.owner_rank, dst);
            for (int r = 0; r < 3; ++r)
                if (uint32_t(r) != s.owner_rank) {
                    loc[r].drafts = loc[s.owner_rank].drafts;
                    loc[r].count = loc[s.owner_rank].count;
                    loc[r].active_mask = loc[s.owner_rank].active_mask;
                    res.st_by_rank[r] = st;
                }
        }
        res.st = st;
        res.rounds = fab.rounds;
        for (int r = 0; r < 3; ++r) {
            res.sent[r] = fab.sent[r];
            res.drafts[r] = loc[r].drafts;
            res.counts[r] = loc[r].count;
        }
        return res;
    };
    if (eff_max <= 1u || !loc[0].active_mask) return finish(OK);
    loop_started = true;

    std::vector<float> partial[3];
    std::vector<uint16_t> down_out[3], h_corr[3], act_shard[3];
    std::vector<float> shard_scores[3], full_scores[3];
    for (int r = 0; r < 3; ++r) {
        partial[r].assign(size_t(bs) * hidden, 0.f);
        down_out[r].assign(size_t(bs) * hidden, 0u);
        h_corr[r].assign(size_t(bs) * hidden, 0u);
        act_shard[r].assign(size_t(bs) * inter_ext[r], 0u);
        shard_scores[r].assign(size_t(bs) * kc, 0.f);
        full_scores[r].assign(size_t(bs) * kc, 0.f);
    }
    std::vector<uint8_t> invalid(size_t(bs) * kc, 0u);
    std::vector<float> act_local[3];
    const uint32_t inter_max = std::max(inter_ext[0], std::max(inter_ext[1], inter_ext[2]));

    const bool owner_scores_all = (v != V_BASELINE);
    const bool owner_computes_down = (v == V1B_ACT_GATHER || v == V2_FULL_REPLICA);

    for (uint32_t j = 1; j < eff_max; ++j) {
        if (!loc[0].active_mask) break;
        const uint32_t ran_mask = loc[0].active_mask;
        Status local_st[3] = {OK, OK, OK};
        if (fault.kind == Fault::ERROR_AT && fault.depth == j) {
            if (fault.rank < 3u) local_st[fault.rank] = fault.code;
            if (fault.rank2 < 3u) local_st[fault.rank2] = fault.code2;
        }

        // ---- phase 1: act + column-sharded tail_down_proj partial ----------
        // prev_tok is per-slot replicated state. In V2 the peers are idle, so
        // the owner must read the token from its own copy for every shard.
        for (int r = 0; r < 3; ++r) {
            const int tok_src = (v == V2_FULL_REPLICA) ? int(s.owner_rank) : r;
            act_local[r].assign(size_t(bs) * inter_ext[r], 0.f);
            for (uint32_t b = 0; b < bs; ++b)
                model_act_row(uint32_t(r), b, j, loc[tok_src].prev_tok[b], inter_ext[r],
                              act_local[r].data() + size_t(b) * inter_ext[r]);
        }
        if (!owner_computes_down) {
            for (int r = 0; r < 3; ++r)
                for (uint32_t b = 0; b < bs; ++b) {
                    model_down_from_act(act_local[r].data() + size_t(b) * inter_ext[r],
                                        inter_ext[r], split32_offset(g.tail_inter, uint32_t(r)),
                                        hidden, partial[r].data() + size_t(b) * hidden);
                    res.down_macs_by[r] += uint64_t(inter_ext[r]) * hidden;
                }
        } else if (v == V1B_ACT_GATHER) {
            // Peers ship the far smaller act shard (collectives.cpp:542-583
            // already handles unequal extents) and the owner rebuilds the
            // three shard-shaped partials from the bytes it received.
            size_t bytes[3];
            for (int r = 0; r < 3; ++r) {
                bytes[r] = size_t(bs) * inter_ext[r] * sizeof(uint16_t);
                for (size_t i = 0; i < act_local[r].size(); ++i)
                    act_shard[r][i] = f32_to_bf16_rne(act_local[r][i], m);
            }
            fab.rounds += 1;
            for (int r = 0; r < 3; ++r) {
                fab.sent[r] += 2u * bytes[r];
                fab.recv[r] += bytes[(r + 1) % 3] + bytes[(r + 2) % 3];
            }
            std::vector<float> recv_act(inter_max);
            for (int r = 0; r < 3; ++r)
                for (uint32_t b = 0; b < bs; ++b) {
                    for (uint32_t c = 0; c < inter_ext[r]; ++c)
                        recv_act[c] = bf16_to_f32(act_shard[r][size_t(b) * inter_ext[r] + c]);
                    model_down_from_act(recv_act.data(), inter_ext[r],
                                        split32_offset(g.tail_inter, uint32_t(r)), hidden,
                                        partial[r].data() + size_t(b) * hidden);
                    res.down_macs_by[s.owner_rank] += uint64_t(inter_ext[r]) * hidden;
                }
        } else {
            for (int r = 0; r < 3; ++r)
                for (uint32_t b = 0; b < bs; ++b) {
                    model_down_from_act(act_local[r].data() + size_t(b) * inter_ext[r],
                                        inter_ext[r], split32_offset(g.tail_inter, uint32_t(r)),
                                        hidden, partial[r].data() + size_t(b) * hidden);
                    res.down_macs_by[s.owner_rank] += uint64_t(inter_ext[r]) * hidden;
                }
        }

        // ---- phase 2: the three-shard down reduction ----------------------
        if (owner_computes_down) {
            reduce3_arrays_to_bf16(partial[0].data(), partial[1].data(), partial[2].data(),
                                   down_out[s.owner_rank].data(), size_t(bs) * hidden, m);
        } else {
            const float *in[3] = {partial[0].data(), partial[1].data(), partial[2].data()};
            float *of[3] = {nullptr, nullptr, nullptr};
            uint16_t *ob[3] = {down_out[0].data(), down_out[1].data(), down_out[2].data()};
            fab.allreduce(bf16_mode(bs * hidden, true), in, bs * hidden, of, ob, m);
        }

        // ---- phase 3: h_corr ---------------------------------------------
        for (int r = 0; r < 3; ++r) {
            if (v != V_BASELINE && uint32_t(r) != s.owner_rank) continue;
            for (uint32_t b = 0; b < bs; ++b) {
                const uint16_t *hb = s.h_base.data() + (size_t(b) * block + j) * hidden;
                model_rms_align(hb, down_out[r].data() + size_t(b) * hidden, s.tail_scale1,
                                s.tail_rms[size_t(b) * (block - 1u) + (j - 1u)], hidden,
                                h_corr[r].data() + size_t(b) * hidden, m);
            }
            if (fault.kind == Fault::PERTURB_HCORR && fault.rank == uint32_t(r) &&
                fault.depth == j)
                for (size_t i = 0; i < h_corr[r].size(); ++i)
                    h_corr[r][i] = f32_to_bf16_rne(bf16_to_f32(h_corr[r][i]) * 1.5f, Mut{});
        }

        // ---- phase 4: shard scoring --------------------------------------
        std::fill(invalid.begin(), invalid.end(), uint8_t(0));
        for (int r = 0; r < 3; ++r) {
            std::fill(shard_scores[r].begin(), shard_scores[r].end(), 0.f);
            const int src = owner_scores_all ? int(s.owner_rank) : r;
            for (uint32_t b = 0; b < bs; ++b) {
                if (j >= s.target_k[b]) continue;  // the compact list is ragged aware
                const uint32_t *ids = s.cand_ids.data() + (size_t(b) * block + j) * kc;
                uint32_t entry = 0;
                for (uint32_t c = 0; c < kc; ++c) {
                    const uint32_t gid = ids[c];
                    if (gid >= g.vocab) {
                        invalid[size_t(b) * kc + c] = 1u;
                        continue;
                    }
                    if (gid < head_off[r] || gid >= head_off[r] + head_rows[r]) continue;
                    shard_scores[r][size_t(b) * kc + c] =
                        model_score(gid, h_corr[src].data() + size_t(b) * hidden, hidden, entry, m);
                    ++entry;
                    ++res.scored_by[src];
                }
            }
        }
        // dspine2.cpp:2007-2016 writes -INFINITY on every rank for invalid ids.
        for (size_t i = 0; i < invalid.size(); ++i)
            if (invalid[i])
                for (int r = 0; r < 3; ++r) shard_scores[r][i] = -INFINITY;

        // ---- phase 5: the score reduction --------------------------------
        if (owner_scores_all) {
            reduce3_arrays(shard_scores[0].data(), shard_scores[1].data(),
                           shard_scores[2].data(), full_scores[s.owner_rank].data(),
                           full_scores[s.owner_rank].size(), m);
        } else {
            const float *in[3] = {shard_scores[0].data(), shard_scores[1].data(),
                                  shard_scores[2].data()};
            float *of[3] = {full_scores[0].data(), full_scores[1].data(), full_scores[2].data()};
            uint16_t *ob[3] = {nullptr, nullptr, nullptr};
            fab.allreduce(host_f32_mode(bs * kc), in, bs * kc, of, ob, m);
        }
        res.scores.push_back(full_scores[s.owner_rank]);

        // ---- phase 6: selection ------------------------------------------
        StepAgree local_agree[3];
        std::memset(local_agree, 0, sizeof(local_agree));
        for (int r = 0; r < 3; ++r) {
            local_agree[r].status = uint32_t(local_st[r]);
            if (owner_scores_all && uint32_t(r) != s.owner_rank) continue;
            for (uint32_t b = 0; b < bs; ++b) {
                if (j >= s.target_k[b] || !(ran_mask & (1u << b))) continue;
                const uint32_t *ids = s.cand_ids.data() + (size_t(b) * block + j) * kc;
                float *sc = full_scores[r].data() + size_t(b) * kc;
                if (fault.kind == Fault::PERTURB_LOCAL_SCORES && fault.rank == uint32_t(r))
                    for (uint32_t c = 0; c < kc; ++c)
                        if (std::isfinite(sc[c])) sc[c] = sc[c] + 1.0f;
                const Pick p = greedy_select(ids, sc, kc, g.vocab, m);
                if (p.st != OK) {
                    local_st[r] = p.st;
                    local_agree[r].status = uint32_t(p.st);
                    break;
                }
                local_agree[r].toks[b] = p.tok;
                loc[r].step_probs[b] = p.prob;
            }
            if (local_st[r] == OK) {
                if (s.min_cum_prob > 0.0)
                    update_greedy_active(bs, s.target_k.data(), j, loc[r].step_probs.data(),
                                         s.min_cum_prob, loc[r].cum_prob.data(),
                                         loc[r].active_mask);
                else
                    for (uint32_t b = 0; b < bs; ++b)
                        if (j + 1u >= s.target_k[b]) loc[r].active_mask &= ~(1u << b);
            }
            local_agree[r].active_mask = loc[r].active_mask;
        }

        // ---- phase 7: agreement ------------------------------------------
        StepAgree peer_store[3][2];
        if (v == V2_FULL_REPLICA) {
            // Nothing crosses the wire per depth: the peers are idle and the
            // owner keeps its own decision until the single final broadcast.
            for (int r = 0; r < 3; ++r) local_st[r] = local_st[s.owner_rank];
        } else {
            const void *lp[3] = {&local_agree[0], &local_agree[1], &local_agree[2]};
            void *peers[3][2];
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < 2; ++k) peers[r][k] = &peer_store[r][k];
            fab.exchange_inline(lp, sizeof(StepAgree), peers);
            for (int r = 0; r < 3; ++r) {
                const StepAgree &p1 = peer_store[r][0];
                const StepAgree &p2 = peer_store[r][1];
                const uint32_t delta = (s.owner_rank + 3u - uint32_t(r)) % 3u;
                const StepAgree &owner_msg =
                    delta == 0u ? local_agree[r] : peer_store[r][delta - 1u];
                local_st[r] = agree_status(local_st[r], Status(p1.status), Status(p2.status), m);
                local_agree[r].status = uint32_t(local_st[r]);
                if (delta != 0u && !m.on(M_OWNER_LOCAL)) {
                    std::memcpy(&local_agree[r], &owner_msg, sizeof(StepAgree));
                    local_agree[r].status = uint32_t(local_st[r]);
                }
            }
        }
        for (int r = 0; r < 3; ++r) res.st_by_rank[r] = local_st[r];
        if (local_st[0] != local_st[1] || local_st[1] != local_st[2])
            return finish(E_PROTOCOL);
        if (local_st[0] != OK) return finish(local_st[0]);

        // Each rank validates and consumes its OWN agreed payload, exactly as
        // dspine2.cpp:2040-2066 fills each rank's own "agreed" from the owner.
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < bs; ++b)
            if ((ran_mask & (1u << b)) && j + 1u < s.target_k[b]) allowed |= (1u << b);
        for (int r = 0; r < 3; ++r) {
            const StepAgree &ag = local_agree[r];
            if (ag.active_mask & ~allowed) return finish(E_PROTOCOL);
            for (uint32_t b = 0; b < bs; ++b) {
                if (j >= s.target_k[b] || !(ran_mask & (1u << b))) continue;
                if (ag.toks[b] >= g.vocab) return finish(E_PROTOCOL);
            }
            for (uint32_t b = 0; b < bs; ++b) {
                if (j >= s.target_k[b] || !(ran_mask & (1u << b))) continue;
                loc[r].prev_tok[b] = ag.toks[b];
                loc[r].drafts[size_t(b) * block + j] = ag.toks[b];
                loc[r].count[b] = uint8_t(j + 1u);
            }
            loc[r].active_mask = ag.active_mask;
        }
        res.masks.push_back(local_agree[s.owner_rank].active_mask);
    }
    return finish(OK);
}

}  // namespace osgt
